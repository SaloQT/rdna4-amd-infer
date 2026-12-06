/* ie_kernels.c -- the GPU kernels for gfx1201 (RDNA4, wave32), in plain C.
 *
 * Build (see Makefile):
 *   clang -x c -std=c11 --target=amdgcn-amd-amdhsa -mcpu=gfx1201 -nogpulib -O3
 *   ld.lld -shared -> build/ie_kernels.hsaco
 *
 * Index, layout, integer dot product, grid, lane split and the order of
 * the wave reduction come from the verified core (core/ie_core.h). In this
 * build ie_dot4_us is the v_dot4_i32_iu8 instruction.
 *
 * Every kernel runs with 256 threads per workgroup (8 waves of 32). The
 * flat work group size 256 is written into the IR by the Makefile (clang 18
 * does not accept amdgpu_flat_work_group_size in C). */
#include "../core/ie_core.h"
#include "../core/ie_ext.h"
#include "ie_wmma_compat.h" /* IE_WMMA_*: the WMMA builtins of gfx12, or their gfx11 equivalents */

#define G __attribute__((address_space(1))) /* global memory */
#define LDS __attribute__((address_space(3), loader_uninitialized))
#define LDSP __attribute__((address_space(3))) /* LDS pointer targets */
#ifndef KERNEL
#define KERNEL __attribute__((amdgpu_kernel, visibility("protected"))) void
#endif
/* the multi-token GEMVs (measured: as functions of their own in the
 * megakernel (noinline) MTP drops 94 -> 71 tokens/s; they stay inlined) */
#ifndef KERNEL_HEAVY
#define KERNEL_HEAVY KERNEL
#endif
#ifndef KERNEL_CALL
#define KERNEL_CALL KERNEL /* the megakernel: a call, not inlined (its registers apart) */
#endif
#ifndef KERNEL_LOOP
#define KERNEL_LOOP KERNEL /* the megakernel: inlined into a per-phase loop function (tools/mk_gen.py) */
#endif
#define NT 256u
/* A tree verify (src/hip.c tree_table): the table of its nodes (node 0: the root, nodes in an order with parent <
 * child), bytes: TR_DEP depth of node t; TR_PATH + 16 j + d: the ancestor of node j at depth d (d <= depth of j; the
 * node itself at its depth); TR_PAR parent of node t; TR_A1 + 16 (d - 1) + t: the ancestor of node t d = 1 .. 3 levels
 * up (0xFF: before the root, from the conv ring); TR_ANC (u16 at 2 t): the ancestors of node t and t itself, without
 * the root, as bits. */
#define TR_DEP 0u
#define TR_PATH 16u
#define TR_PAR 272u
#define TR_A1 288u
#define TR_ANC 336u
static inline unsigned tr_anc(const G unsigned char *tr, unsigned t) { return (u32)((const G unsigned short *)(tr + TR_ANC))[t]; }

typedef unsigned int u32x4 __attribute__((ext_vector_type(4)));
typedef float f32x4 __attribute__((ext_vector_type(4)));
typedef unsigned char u8;
typedef unsigned short u16;
typedef signed char i8;
typedef _Float16 f16;

/* Raw GGUF IQ/K blocks (MAT_RAWQ): one source with the CPU backend
 * (kernels/ie_iqraw.inc). The block pointer is a global pointer. */
#define IE_RQP const G u8
#define IE_RQF const G float
#define IE_RQU const G u32
#include "ie_iqraw.inc"
/* The KV cache element: fp16 (half the memory of f32: 128K positions of
 * Qwen3.8-27B in 9.1 GB), or f32 with -DIE_KV_F32. The attention kernels
 * read it as f32 (exact), so only the store rounds. The host finds the type
 * by the kernel ie_kv_f16 (present only in the fp16 build). */
#ifdef IE_KV_F32
typedef float kvt;
typedef float kv4 __attribute__((ext_vector_type(4)));
#else
typedef _Float16 kvt;
typedef _Float16 kv4 __attribute__((ext_vector_type(4)));
#endif
#define KV4(p, i) __builtin_convertvector(((const G kv4 *)(p))[i], f32x4) /* 4 elements as f32 */

/* The q8_0 KV cache (-DIE_KV_Q8, build/ie_kernels_q8.hsaco; the host picks it
 * with IE_KV_Q8=1): about half the memory of fp16. For each position and KV
 * head one record of hd bytes (int8 values) and hd / 32 fp16 scales (one per
 * block of 32 values along the head dimension): value = q * scale, with
 * scale = max|x| / 127 rounded to fp16 and q = round(x / scale). The value is
 * exact in f32, so every attention kernel reads the same numbers. A record is
 * hd * 17 / 16 bytes (272 for hd = 256: 16-byte aligned). Only the qwen35
 * kernels (hd % 32 == 0) are converted; the host refuses q8 for the others.
 * The kernels pass kc/vc as before (typed pointers to the layer's rows) and
 * the macros below use their hd, n_kv and kvd:
 *   kvrow_t r = KVROWP(kc, p, kh)   the row (record) of position p, KV head kh
 *   KVAT(r, i)                      element i of that row as a float
 *   KVLD4(kc, p, kh, e4)            elements 4 e4 .. 4 e4 + 3 of the row, f32x4
 *   KVLD4O(kc, p, kh, eo, e4)       the same from element eo (a multiple of 4) on */
#if defined(IE_KV_Q8) && defined(IE_KV_Q4)
#error "IE_KV_Q8 and IE_KV_Q4"
#endif
#if defined(IE_KV_Q8) || defined(IE_KV_Q4)
#define IE_KV_QUANT 1 /* the cache is quantized: the records of KVROWP */
#endif
/* The 4-bit KV cache (-DIE_KV_Q4, build/ie_kernels_q4.hsaco; the host picks it with IE_KV_Q4=1): for each position and
 * KV head one record of hd / 2 bytes (value i in byte i / 2, an even i in the low nibble) and then hd / 32 pairs of
 * fp16 (d, m), one pair per block of 32 values along the head dimension: value = fmaf(q, d, m) with q = 0 .. 15,
 * m = the block's minimum rounded to fp16, d = (max - min) / 15 rounded to fp16, q = round((x - m) / d) limited to
 * 0 .. 15. The value is exact in f32, so every attention kernel reads the same numbers. A record is hd * 5 / 8 bytes
 * (160 for hd = 256: 16-byte aligned). The same macros as for q8_0. */
#ifdef IE_KV_Q4
#define KVR(hd) ((hd) / 2 + (hd) / 8) /* bytes of a record */
typedef const G u8 *kvrow_t;
#define KVROWP(c, p, kh) ((void)kvd, ((const G u8 *)(c)) + ((unsigned long)(p) * n_kv + (kh)) * KVR(hd))
static inline float kvq_1(kvrow_t r, u32 hd, u32 i) {
  const G f16 *dm = (const G f16 *)(r + hd / 2) + 2u * (i >> 5);
  return __builtin_fmaf((float)(((u32)r[i >> 1] >> (4u * (i & 1u))) & 15u), (float)dm[0], (float)dm[1]);
}
static inline f32x4 kvq_4(kvrow_t r, u32 hd, u32 e4) {
  const u32 w = ((const G unsigned short *)r)[e4];
  const G f16 *dm = (const G f16 *)(r + hd / 2) + 2u * (e4 >> 3);
  const float d = (float)dm[0], m = (float)dm[1];
  return (f32x4){__builtin_fmaf((float)(w & 15u), d, m), __builtin_fmaf((float)((w >> 4) & 15u), d, m),
                 __builtin_fmaf((float)((w >> 8) & 15u), d, m), __builtin_fmaf((float)(w >> 12), d, m)};
}
#define KVAT(r, i) kvq_1(r, hd, i)
#define KVLD4(c, p, kh, e4) kvq_4(KVROWP(c, p, kh), hd, e4)
#define KVLD4O(c, p, kh, eo, e4) kvq_4(KVROWP(c, p, kh), hd, (eo) / 4u + (e4))
#elif defined(IE_KV_Q8)
#define KVR(hd) ((hd) + ((hd) >> 4)) /* bytes of a record */
typedef const G u8 *kvrow_t;
#define KVROWP(c, p, kh) ((void)kvd, ((const G u8 *)(c)) + ((unsigned long)(p) * n_kv + (kh)) * KVR(hd))
static inline float kvq_1(kvrow_t r, u32 hd, u32 i) {
  return (float)((const G i8 *)r)[i] * (float)((const G f16 *)(r + hd))[i >> 5];
}
static inline f32x4 kvq_4(kvrow_t r, u32 hd, u32 e4) {
  const u32 w = ((const G u32 *)r)[e4];
  const float s = (float)((const G f16 *)(r + hd))[e4 >> 3];
  return (f32x4){s * (float)(i8)w, s * (float)(i8)(w >> 8), s * (float)(i8)(w >> 16), s * (float)(i8)(w >> 24)};
}
#define KVAT(r, i) kvq_1(r, hd, i)
#define KVLD4(c, p, kh, e4) kvq_4(KVROWP(c, p, kh), hd, e4)
#define KVLD4O(c, p, kh, eo, e4) kvq_4(KVROWP(c, p, kh), hd, (eo) / 4u + (e4))
#else
typedef const G kvt *kvrow_t;
#define KVROWP(c, p, kh) ((c) + (unsigned long)(p) * kvd + (kh) * hd)
#define KVAT(r, i) ((r)[i])
#define KVLD4(c, p, kh, e4) KV4(c, ((unsigned long)(p) * kvd + (kh) * hd) / 4u + (e4))
#define KVLD4O(c, p, kh, eo, e4) KV4(c, ((unsigned long)(p) * kvd + (kh) * hd + (eo)) / 4u + (e4))
#endif

static inline u32 tid(void) { return __builtin_amdgcn_workitem_id_x(); }
#ifdef IE_MEGA
/* The megakernel (kernels/ie_mk.c): a workgroup runs the workgroups of the
 * kernels one after another; the interpreter writes the current one here
 * (x, y, the number of workgroups in x) before it calls the kernel body. */
/* one copy per wave (lane 0 writes it, the wave reads it): the waves need
 * not meet to pass it, so the waves of a GEMV run their rows apart */
static LDS u32 mk_vid[8][4];
static inline u32 wgid(void) { return __builtin_amdgcn_readfirstlane(mk_vid[__builtin_amdgcn_workitem_id_x() >> 5][0]); }
static inline u32 tokid(void) { return __builtin_amdgcn_readfirstlane(mk_vid[__builtin_amdgcn_workitem_id_x() >> 5][1]); }
static inline u32 ngroups_x(void) { return __builtin_amdgcn_readfirstlane(mk_vid[__builtin_amdgcn_workitem_id_x() >> 5][2]); }
#else
static inline u32 wgid(void) { return __builtin_amdgcn_workgroup_id_x(); }
/* Token index of a multi-token launch (grid dimension y; 0 for one token).
 * The kernels that take byte strides move their pointers by y strides. */
static inline u32 tokid(void) { return __builtin_amdgcn_workgroup_id_y(); }
/* the number of launched workgroups in x (the host may add idle ones): the
 * dispatch packet's grid_size_x (byte 12) over the workgroup size */
static inline u32 ngroups_x(void) {
  return ((const __attribute__((address_space(4))) u32 *)__builtin_amdgcn_dispatch_ptr())[3] / 256u;
}
#endif
static inline u32 lane(void) { return tid() & 31u; }
#define TOK(p, s) ((p) ? (__typeof__(p))((G u8 *)(p) + (unsigned long)tokid() * (s)) : (p))
#define TOKC(p, s) ((__typeof__(p))((const G u8 *)(p) + (unsigned long)tokid() * (s)))

/* Workgroup barrier with the memory ordering of LDS and global memory. */
static inline void barrier(void) {
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup");
  __builtin_amdgcn_s_barrier();
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");
}

/* Workgroup barrier for LDS only: global loads still in flight stay in
 * flight (barrier() waits for them and invalidates the L0 cache). For
 * kernels whose threads do not exchange data through global memory. */
static inline void lbarrier(void) {
  __asm__ volatile(IE_ASM_WAIT_DS ::: "memory");
  __builtin_amdgcn_s_barrier();
  __asm__ volatile("" ::: "memory");
}

/* Value of lane (this lane + off) of the wave: ds_bpermute (byte address). */
static inline float shfl_xor_f(float v, u32 m) {
  return __builtin_bit_cast(float, __builtin_amdgcn_ds_bpermute((int)((lane() ^ m) * 4u), __builtin_bit_cast(int, v)));
}

/* The wave reduction of ie_tree: step m (1..5) adds the value of lane
 * i + (32 >> m), i.e. shuffle down by 16, 8, 4, 2, 1. Lane 0 holds the sum
 * (law wave_sum). Other lanes hold partial values. */
/* The same reduction with DPP (register moves, no LDS). Step 1: lane i of
 * row 0 gets lane i + 16 (v_permlanex16 with the identity selects). Steps
 * 2-5: lane i gets lane i + 8, 4, 2, 1 inside its row of 16 (DPP row_shl;
 * a source past the row reads 0). Lane 0 adds exactly the same values in
 * the same order as with the shuffles, so its result is the same. */
static inline int xrow_i(int v) { return __builtin_amdgcn_permlanex16(v, v, 0x76543210, 0xfedcba98, false, false); }
static inline int shl_i(int v, int n) {
  switch (n) { /* the DPP control must be a constant: row_shl:n = 0x100 + n */
    case 8: return __builtin_amdgcn_update_dpp(0, v, 0x108, 0xF, 0xF, true);
    case 4: return __builtin_amdgcn_update_dpp(0, v, 0x104, 0xF, 0xF, true);
    case 2: return __builtin_amdgcn_update_dpp(0, v, 0x102, 0xF, 0xF, true);
    default: return __builtin_amdgcn_update_dpp(0, v, 0x101, 0xF, 0xF, true);
  }
}
#define F2I(x) __builtin_bit_cast(int, (x))
#define I2F(x) __builtin_bit_cast(float, (x))
static inline float wave_tree_f(float v) {
  v += I2F(xrow_i(F2I(v)));
  v += I2F(shl_i(F2I(v), 8));
  v += I2F(shl_i(F2I(v), 4));
  v += I2F(shl_i(F2I(v), 2));
  v += I2F(shl_i(F2I(v), 1));
  return v;
}
static inline u32 wave_tree_u(u32 v) {
  v += (u32)xrow_i((int)v);
  v += (u32)shl_i((int)v, 8);
  v += (u32)shl_i((int)v, 4);
  v += (u32)shl_i((int)v, 2);
  v += (u32)shl_i((int)v, 1);
  return v;
}
/* The maximum of a wave (v >= 0: a source past the row reads 0), in every lane. */
static inline float wave_max_pos(float v) {
  v = __builtin_fmaxf(v, I2F(xrow_i(F2I(v))));
  v = __builtin_fmaxf(v, I2F(shl_i(F2I(v), 8)));
  v = __builtin_fmaxf(v, I2F(shl_i(F2I(v), 4)));
  v = __builtin_fmaxf(v, I2F(shl_i(F2I(v), 2)));
  v = __builtin_fmaxf(v, I2F(shl_i(F2I(v), 1)));
  return I2F(__builtin_amdgcn_readlane(F2I(v), 0));
}
/* The sum of a wave, in every lane. */
static inline float wave_sum_all(float v) { return I2F(__builtin_amdgcn_readlane(F2I(wave_tree_f(v)), 0)); }

/* The wave maximum (any sign; v of every lane), in every lane: DPP inside
 * each row of 16 (a lane past the row keeps its own value), then the two rows. */
static inline float wave_max_any(float v) {
  v = __builtin_fmaxf(v, I2F(__builtin_amdgcn_update_dpp(F2I(v), F2I(v), 0x108, 0xF, 0xF, false)));
  v = __builtin_fmaxf(v, I2F(__builtin_amdgcn_update_dpp(F2I(v), F2I(v), 0x104, 0xF, 0xF, false)));
  v = __builtin_fmaxf(v, I2F(__builtin_amdgcn_update_dpp(F2I(v), F2I(v), 0x102, 0xF, 0xF, false)));
  v = __builtin_fmaxf(v, I2F(__builtin_amdgcn_update_dpp(F2I(v), F2I(v), 0x101, 0xF, 0xF, false)));
  return __builtin_fmaxf(I2F(__builtin_amdgcn_readlane(F2I(v), 0)), I2F(__builtin_amdgcn_readlane(F2I(v), 16)));
}

/* Workgroup sum (all 256 threads); every thread gets the result. */
static LDS float red_sum[8];
static inline float wg_sum(float v) {
  v = wave_tree_f(v);
  if (lane() == 0u) red_sum[tid() >> 5] = v;
  lbarrier();
  float s = 0.0f;
  for (u32 w = 0; w < 8u; w++) s += red_sum[w];
  lbarrier();
  return s;
}
static LDS float red_max[8];
static inline float wg_max(float v) {
  v = wave_max_any(v);
  if (lane() == 0u) red_max[tid() >> 5] = v;
  lbarrier();
  float s = red_max[0];
  for (u32 w = 1; w < 8u; w++) s = __builtin_fmaxf(s, red_max[w]);
  lbarrier();
  return s;
}

/* ------------------------------------------------------------------ embed */

/* out[0..cols) = row tok of a Q4 matrix (GPU layout). One workgroup. */
KERNEL ie_embed_q4(G float *out, const G u32 *qw, const G f16 *qs, u32 nb, u32 tok, float sc) {
  for (u32 e = tid(); e < nb * 32u; e += NT) {
    const u32 b = e >> 5, j = e & 31u;
    const u32 w = qw[ie_q4_dst_word(tok, b, ie_q4_word_of(j), nb)];
    out[e] = (float)qs[ie_q4_dst_scale(tok, b, nb)] * (float)((int)ie_q4_nib(w, j) - 8) * sc;
  }
}

/* out[0..nb*32) = row tok of a Q8_0 matrix (GPU layout). One workgroup. */
KERNEL ie_embed_q8(G float *out, const G u32 *qw, const G f16 *qs, u32 nb, u32 tok, float sc) {
  for (u32 e = tid(); e < nb * 32u; e += NT) {
    const u32 b = e >> 5, j = e & 31u;
    const u32 w = qw[ie_q8_dst_word(tok, b, j >> 2, nb)];
    out[e] = (float)qs[ie_q8_dst_scale(tok, b, nb)] * (float)(i8)ie_byte(w, j & 3u) * sc;
  }
}

/* ie_embed_q8 for a prompt chunk: grid (nb * 32 / NT, T), token toks[grid y] into the row out + grid y * os bytes */
KERNEL ie_embed_q8_t(G float *out, const G u32 *qw, const G f16 *qs, u32 nb, const G u32 *toks, u32 os, float sc) {
  const u32 e = wgid() * NT + tid();
  if (e >= nb * 32u) return;
  const u32 tok = toks[tokid()], b = e >> 5, j = e & 31u;
  const u32 w = qw[ie_q8_dst_word(tok, b, j >> 2, nb)];
  TOK(out, os)[e] = (float)qs[ie_q8_dst_scale(tok, b, nb)] * (float)(i8)ie_byte(w, j & 3u) * sc;
}

/* out = row tok of an f32 matrix. One workgroup. */
KERNEL ie_embed_f32(G float *out, const G float *f, u32 cols, u32 tok, float sc) {
  for (u32 e = tid(); e < cols; e += NT) out[e] = f[(unsigned long)tok * cols + e] * sc;
}

/* ---------------------------------------------------------------- rmsnorm */


/* ------------------------------------------------------------- quantize */

/* Q8 activations. q buffer: int8 values [32 nb], then float d [nb], then
 * u32 asum [nb]. quant_wave: lane j of a wave holds element j of block b;
 * every lane of the wave must call it (it shuffles). The fused kernels
 * (rmsnorm, attention, swiglu) call the same function, so their Q8 copy is
 * the one ie_quant_q8 would write. */
static inline void quant_wave(float v, u32 b, G u8 *q, u32 nb) {
  const u32 j = lane();
  const float amax = wave_max_pos(__builtin_fabsf(v));
  const float d = amax / 127.0f;
  const int qi = d != 0.0f ? (int)__builtin_roundf(v / d) : 0;
  ((G i8 *)q)[b * 32u + j] = (i8)qi;
  const u32 s = wave_tree_u((u32)qi); /* asum (ie_q8_sum semantics) */
  if (j == 0u) {
    ((G float *)(q + 32u * nb))[b] = d;
    ((G u32 *)(q + 36u * nb))[b] = s;
  }
}

#ifdef IE_KV_Q4
/* Store value i of a KV head (v: this thread's value, 0 past hd) into the 4-bit record rec: wave j holds block j
 * (hd % 32 == 0), every lane of the wave must call it. d and m are rounded to fp16 first and the values use the
 * rounded numbers, so the stored numbers are exactly what the attention kernels read. */
static inline float kvq_wmax(float v) { /* the maximum of a wave (any sign), in every lane */
  for (u32 k = 16u; k >= 1u; k >>= 1) v = __builtin_fmaxf(v, shfl_xor_f(v, k));
  return v;
}
static inline void kvq_store(float v, G u8 *rec, u32 hd, u32 i) {
  const float mx = kvq_wmax(v), mn = -kvq_wmax(-v);
  const f16 dh = (f16)((mx - mn) / 15.0f), mh = (f16)mn;
  const float d = (float)dh, m = (float)mh;
  int qi = d != 0.0f ? (int)__builtin_roundf((v - m) / d) : 0;
  qi = qi > 15 ? 15 : qi < 0 ? 0 : qi;
  const int qn = (int)shfl_xor_f((float)qi, 1u); /* the value of the next lane (an even lane writes the byte) */
  if (i < hd && (lane() & 1u) == 0u) rec[i >> 1] = (u8)(qi | (qn << 4));
  if (lane() == 0u && i < hd) {
    ((G f16 *)(rec + hd / 2))[2u * (i >> 5)] = dh;
    ((G f16 *)(rec + hd / 2))[2u * (i >> 5) + 1u] = mh;
  }
}
#endif
#ifdef IE_KV_Q8
/* Store value i of a KV head (v: this thread's value, 0 past hd) into the q8
 * record rec: wave j holds block j (hd % 32 == 0), every lane of the wave must
 * call it. The scale is rounded to fp16 first and the values use the rounded
 * scale, so the stored numbers are exactly what the attention kernels read. */
static inline void kvq_store(float v, G u8 *rec, u32 hd, u32 i) {
  const float amax = wave_max_pos(__builtin_fabsf(v));
  const f16 sh = (f16)(amax / 127.0f);
  const float s = (float)sh;
  int qi = s != 0.0f ? (int)__builtin_roundf(v / s) : 0;
  qi = qi > 127 ? 127 : qi < -127 ? -127 : qi;
  if (i < hd) ((G i8 *)rec)[i] = (i8)qi;
  if (lane() == 0u && i < hd) ((G f16 *)(rec + hd))[i >> 5] = sh;
}
#endif

/* One wave per block of 32, 8 blocks per workgroup. */
KERNEL ie_quant_q8(const G float *x, G u8 *q, u32 nb, u32 xs, u32 qs) {
  x = TOKC(x, xs), q = TOK(q, qs);
  const u32 b = wgid() * 8u + (tid() >> 5);
  if (b >= nb) return; /* whole waves leave together */
  quant_wave(x[b * 32u + lane()], b, q, nb);
}

/* y = x / sqrt(mean(x^2) + eps) * w. One workgroup. n is a multiple of 32.
 * If q is not NULL, also write the Q8 copy of y (fused quantize): wave w
 * does the blocks w, w + 8, ...; each lane stores and quantizes its own y. */
static inline void rmsnorm_wg(const G float *x, const G float *w, G float *y, u32 n, float eps, G u8 *q) {
  float ss = 0.0f;
  for (u32 i = tid(); i < n; i += NT) ss += x[i] * x[i];
  ss = wg_sum(ss);
  const float s = 1.0f / __builtin_sqrtf(ss / (float)n + eps);
  const u32 nb = n >> 5;
  for (u32 b = tid() >> 5; b < nb; b += 8u) {
    const u32 i = b * 32u + lane();
    const float v = x[i] * s * w[i];
#ifdef IE_MEGA
    y[i] = v;
#else
    if (y) y[i] = v;
#endif
    if (q) quant_wave(v, b, q, nb);
  }
}
/* The RMSNorm op: ceil(n / 256) workgroups. Every workgroup computes the
 * whole sum of squares (the same code, so the same value in every
 * workgroup); then wave v of workgroup g normalizes and quantizes block
 * g * 8 + v only. n is a multiple of 32. */
KERNEL ie_rmsnorm(const G float *x, const G float *w, G float *y, u32 n, float eps, G u8 *q, u32 xs, u32 ys, u32 qs) {
  x = TOKC(x, xs), y = TOK(y, ys), q = TOK(q, qs);
  float ss = 0.0f;
  u32 i0 = tid();
  for (; i0 + 7u * NT < n; i0 += 8u * NT) { /* 8 loads in flight; the same order of the sums */
    float v[8];
#pragma unroll
    for (u32 k = 0; k < 8u; k++) v[k] = x[i0 + k * NT];
#pragma unroll
    for (u32 k = 0; k < 8u; k++) ss += v[k] * v[k];
  }
  for (; i0 < n; i0 += NT) ss += x[i0] * x[i0];
  ss = wg_sum(ss);
  const float s = 1.0f / __builtin_sqrtf(ss / (float)n + eps);
  const u32 nb = n >> 5, b = wgid() * 8u + (tid() >> 5);
  if (b < nb) { /* whole waves */
    const u32 i = b * 32u + lane();
    const float v = x[i] * s * w[i];
#ifdef IE_MEGA
    y[i] = v;
#else
    if (y) y[i] = v;
#endif
    if (q) quant_wave(v, b, q, nb);
  }
}

/* ie_rmsnorm with every load in flight at once: the loads of the sum of squares (n / 256 per thread, up to 24)
 * and this thread's x and w for the output (element wgid * 256 + tid, read here too) are issued before the
 * first add, so the kernel waits for memory once, not 3 to 5 times. The same sums in the same order, and the
 * same output arithmetic, as ie_rmsnorm. An n that is not a multiple of 256 takes ie_rmsnorm's loops. */
KERNEL ie_rmsnorm_f(const G float *x, const G float *w, G float *y, u32 n, float eps, G u8 *q, u32 xs, u32 ys, u32 qs) {
  x = TOKC(x, xs), y = TOK(y, ys), q = TOK(q, qs);
  const u32 nb = n >> 5, b = wgid() * 8u + (tid() >> 5), i = b * 32u + lane();
  float xi = 0.0f, wi = 0.0f;
  float ss = 0.0f;
  if ((n & (NT - 1u)) == 0u && n <= 24u * NT) {
    float v[24];
#pragma unroll
    for (u32 k = 0; k < 24u; k++) v[k] = k * NT < n ? x[tid() + k * NT] : 0.0f;
    if (b < nb) xi = x[i], wi = w[i];
#pragma unroll
    for (u32 k = 0; k < 24u; k++)
      if (k * NT < n) ss += v[k] * v[k];
  } else {
    u32 i0 = tid();
    for (; i0 + 7u * NT < n; i0 += 8u * NT) {
      float v[8];
#pragma unroll
      for (u32 k = 0; k < 8u; k++) v[k] = x[i0 + k * NT];
#pragma unroll
      for (u32 k = 0; k < 8u; k++) ss += v[k] * v[k];
    }
    for (; i0 < n; i0 += NT) ss += x[i0] * x[i0];
    if (b < nb) xi = x[i], wi = w[i];
  }
  ss = wg_sum(ss);
  const float s = 1.0f / __builtin_sqrtf(ss / (float)n + eps);
  if (b < nb) { /* whole waves */
    const float v = xi * s * wi;
#ifdef IE_MEGA
    y[i] = v;
#else
    if (y) y[i] = v;
#endif
    if (q) quant_wave(v, b, q, nb);
  }
}

/* ------------------------------------------------------------------ GEMV */

/* The fused RMSNorm of a GEMV result y (rows elements): every workgroup
 * makes its rows visible and counts itself; the last one (count[0] reaches
 * ngroups) computes ny = rmsnorm(y) * nw and its Q8 copy nq, then sets the
 * count back to 0 for the next GEMV. Every thread of the workgroup calls it. */
static LDS u32 gm_last;
static inline void gemv_norm_tail(const G float *y, u32 rows, const G float *nw, G float *ny, G u8 *nq, float eps,
                                  G u32 *count) {
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
  barrier();
  const u32 ngroups = ngroups_x(); /* the launched workgroups (the host may add idle ones) */
  /* the counters between workgroups (here, argmax and the split attentions) are device-scope atomics between
   * the agent-scope fences: a system-scope one also wrote back and invalidated the caches per workgroup */
  if (tid() == 0u) gm_last = __scoped_atomic_fetch_add(count, 1u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE) == ngroups - 1u;
  barrier();
  if (!gm_last) return;
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
  rmsnorm_wg(y, nw, ny, rows, eps, nq);
  if (tid() == 0u) *count = 0u;
}

/* The fused epilogue of a GEMV row (the CPU backend does the same, in the
 * same order): y = acc (+ bias[r]) then (res[r] +) y. */
static inline float epilogue(float acc, u32 r, const G float *bias, const G float *res) {
  float y = acc;
  if (bias) y = y + bias[r];
  if (res) y = res[r] + y;
  return y;
}

/* GEMV_U: blocks per lane per loop step. The loads of the GEMV_U blocks are
 * all issued before the first dot product, so a lane waits for memory once
 * per step, not once per block. A block past nb loads block t (valid) again
 * and adds 0.0f. The terms are added in block order, as before (and as
 * the CPU backend does). */
#ifndef GEMV_U
#define GEMV_U 2u
#endif


/* y = W x: W is Q4 (GPU layout: words qw, f16 scales qs), x is Q8 (as
 * written by ie_quant_q8). Grid: ie_gemv_ngroups(rows) workgroups of 8
 * waves; wave v of workgroup g does row ie_gemv_row(g, v); lane l does the
 * blocks ie_lane_blk(l, t) < nb; then the ie_tree wave reduction. */
static inline void gemv_q4q8_rows(u32 g, const G u32 *qw, const G f16 *qs, const G u8 *xq, G float *y, u32 rows,
                                  u32 nb, const G float *bias, const G float *res) {
  const u32 r = ie_gemv_row(g, tid() >> 5), l = lane();
  if (r < rows) {
    const G u32 *aw = (const G u32 *)xq;
    const G float *da = (const G float *)(xq + 32u * nb);
    const G u32 *asum = (const G u32 *)(xq + 36u * nb);
    float acc = 0.0f;
    for (u32 t = 0; ie_lane_blk(l, t) < nb; t += GEMV_U) {
      u32x4 w4[GEMV_U], a0[GEMV_U], a1[GEMV_U];
      float sc[GEMV_U];
      u32 as[GEMV_U];
      int ok[GEMV_U];
      for (u32 k = 0; k < GEMV_U; k++) {
        ok[k] = ie_lane_blk(l, t + k) < nb;
        const u32 b = ok[k] ? ie_lane_blk(l, t + k) : ie_lane_blk(l, t);
        /* one 128-bit load of the 4 nibble words, two of the 8 activation words */
        w4[k] = *(const G u32x4 *)(qw + ie_q4_dst_word(r, b, 0u, nb));
        a0[k] = *(const G u32x4 *)(aw + b * 8u);
        a1[k] = *(const G u32x4 *)(aw + b * 8u + 4u);
        sc[k] = (float)qs[ie_q4_dst_scale(r, b, nb)] * da[b];
        as[k] = asum[b];
      }
      for (u32 k = 0; k < GEMV_U; k++) {
        /* no branch: a branch lets the compiler sink the loads into it */
        const u32 wq[4] = {w4[k].x, w4[k].y, w4[k].z, w4[k].w};
        const u32 av[8] = {a0[k].x, a0[k].y, a0[k].z, a0[k].w, a1[k].x, a1[k].y, a1[k].z, a1[k].w};
        const Mem qm = {wq}, am = {av};
        const int dot = (int)ie_q4q8_block(qm, 0u, am, 0u, as[k]);
        acc += ok[k] ? sc[k] * (float)dot : 0.0f; /* + 0.0f leaves acc unchanged */
      }
    }
    acc = wave_tree_f(acc);
    if (l == 0u) y[r] = epilogue(acc, r, bias, res);
  }
}

KERNEL ie_gemv_q4q8(const G u32 *qw, const G f16 *qs, const G u8 *xq, G float *y, u32 rows, u32 nb,
                  const G float *bias, const G float *res, const G float *nw, G float *ny, G u8 *nq, float eps,
                  G u32 *count) {
  gemv_q4q8_rows(wgid(), qw, qs, xq, y, rows, nb, bias, res);
  if (nw) gemv_norm_tail(y, rows, nw, ny, nq, eps, count);
}

/* y = W x: W is MAT_Q4K (GGUF Q4_K repacked, src/model.h: the nibbles as
 * Q4_0 blocks, values 0..15; qs: (scale | min << 8) per sub-block of 32,
 * then (f16 d, f16 dmin) per super-block of 256), x is Q8. The same grid,
 * lanes and reduction as ie_gemv_q4q8. Per sub-block b:
 *   dq = sum q a = ie_q4k_dot (law q4k_dot),
 *   acc += da * ((d sc) dq - (dmin mn) asum)   (no fused multiply-add).
 * ie_gemv_q4kq8_tr does the same arithmetic in the same order per token. */
/* The rows of workgroup g (a task of the megakernel: g need not be wgid()). */
static inline void gemv_q4kq8_rows(u32 g, const G u32 *qw, const G u16 *qs, const G u8 *xq, G float *y, u32 rows,
                                   u32 nb, const G float *bias, const G float *res) {
#pragma clang fp contract(off)
  const u32 r = ie_gemv_row(g, tid() >> 5), l = lane();
  if (r < rows) {
    const G u32 *aw = (const G u32 *)xq;
    const G float *da = (const G float *)(xq + 32u * nb);
    const G u32 *asum = (const G u32 *)(xq + 36u * nb);
    const G u16 *smr = qs + ie_q4k_sm(r, 0u, nb);
    const G f16 *ddr = (const G f16 *)qs + ie_q4k_dd(rows, r, 0u, nb);
    float acc = 0.0f;
    for (u32 t = 0; ie_lane_blk(l, t) < nb; t += GEMV_U) {
      u32x4 w4[GEMV_U], a0[GEMV_U], a1[GEMV_U];
      u32 bk[GEMV_U], sm[GEMV_U], as[GEMV_U];
      float dv[GEMV_U], mv[GEMV_U], dav[GEMV_U];
      int ok[GEMV_U];
      for (u32 k = 0; k < GEMV_U; k++) { /* all loads of the step first */
        ok[k] = ie_lane_blk(l, t + k) < nb;
        bk[k] = ok[k] ? ie_lane_blk(l, t + k) : ie_lane_blk(l, t);
        w4[k] = *(const G u32x4 *)(qw + ie_q4_dst_word(r, bk[k], 0u, nb));
        a0[k] = *(const G u32x4 *)(aw + bk[k] * 8u);
        a1[k] = *(const G u32x4 *)(aw + bk[k] * 8u + 4u);
        sm[k] = smr[bk[k]];
        dv[k] = (float)ddr[(bk[k] >> 3) * 2u], mv[k] = (float)ddr[(bk[k] >> 3) * 2u + 1u];
        as[k] = asum[bk[k]], dav[k] = da[bk[k]];
      }
      for (u32 k = 0; k < GEMV_U; k++) {
        const u32 wq[4] = {w4[k].x, w4[k].y, w4[k].z, w4[k].w};
        const u32 av[8] = {a0[k].x, a0[k].y, a0[k].z, a0[k].w, a1[k].x, a1[k].y, a1[k].z, a1[k].w};
        const Mem qm = {wq}, am = {av};
        const int dq = (int)ie_q4k_dot(qm, 0u, am, 0u); /* sum q a (law q4k_dot) */
        /* the arithmetic of q4k_term */
        const float sc = dv[k] * (float)(sm[k] & 63u), mm = mv[k] * (float)(sm[k] >> 8);
        /* acc = fma(sc dq, da, acc); acc = fma(-mm, da asum, acc) (explicit fma: the same in every Q4K kernel) */
        const float x = dav[k] * (float)(int)as[k];
        const float a1 = __builtin_fmaf(sc * (float)dq, dav[k], acc), a2 = __builtin_fmaf(-mm, x, a1);
        acc = ok[k] ? a2 : acc;
      }
    }
    acc = wave_tree_f(acc);
    if (l == 0u) y[r] = epilogue(acc, r, bias, res);
  }
}

KERNEL ie_gemv_q4kq8(const G u32 *qw, const G u16 *qs, const G u8 *xq, G float *y, u32 rows, u32 nb,
                     const G float *bias, const G float *res, const G float *nw, G float *ny, G u8 *nq, float eps,
                     G u32 *count) {
  gemv_q4kq8_rows(wgid(), qw, qs, xq, y, rows, nb, bias, res);
  if (nw) gemv_norm_tail(y, rows, nw, ny, nq, eps, count);
}

/* Probe for the megakernel: a persistent grid (any size) loops over the
 * workgroups of ie_gemv_q4kq8 (no fused norm). The same rows, the same
 * arithmetic: the output is bitwise equal. */
KERNEL ie_gemv_q4kq8_p(const G u32 *qw, const G u16 *qs, const G u8 *xq, G float *y, u32 rows, u32 nb,
                       const G float *bias, const G float *res) {
  const u32 ng = ie_gemv_ngroups(rows), np = __builtin_amdgcn_grid_size_x() / 256u;
  for (u32 g = wgid(); g < ng; g += np) gemv_q4kq8_rows(g, qw, qs, xq, y, rows, nb, bias, res);
}

/* Grid barrier of the persistent kernels (the megakernel, kernels/ie_mk.c).
 * ws[0]: arrival counter, never reset: each workgroup adds 1 and waits until
 * it reaches target (wrapping u32 compare). ws[1]: abort flag. Every wait is
 * bounded by a 250 ms real GPU wall-clock guard (s_sendmsg_rtnl 0x83, 100 MHz
 * clock, checked every 256 spins): on timeout the workgroup sets the abort flag
 * and every workgroup leaves. Returns 0 on abort. Every thread calls it. */
#ifndef MK_SPIN
#define MK_SPIN 400000u
#endif
#ifndef MK_TIMEOUT_TICKS
#define MK_TIMEOUT_TICKS 25000000ull /* 250 ms on 100 MHz GPU wall clock */
#endif
static LDS u32 mk_ok;
#ifndef MK_PFCHUNK
#define MK_PFCHUNK 16384u
#endif
/* While it waits, the workgroup prefetches (s_prefetch_data: no registers,
 * no wait) the next chunks of [pa, pa + cap) into the caches: chunks of
 * MK_PFCHUNK bytes claimed with an atomic add on *cur (cap 0: no prefetch). */
static inline int mk_grid_sync_pf(G u32 *ws, u32 target, G u32 *cur, const G u8 *pa, u32 cap) {
  /* every wave makes its stores visible to the device, then the workgroup
   * meets, then one thread counts it (a release by thread 0 alone does not
   * cover the stores of the other waves) */
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
  barrier();
  if (tid() == 0u) {
    __scoped_atomic_fetch_add(&ws[0], 1u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
    const unsigned long t0 = __builtin_amdgcn_s_sendmsg_rtnl(0x83);
    u32 r = 0u, pf = cap != 0u;
    for (u32 i = 0u;; i++) {
      if ((int)(__scoped_atomic_load_n(&ws[0], __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE) - target) >= 0) { r = 1u; break; }
      if ((i & 31u) == 31u && __scoped_atomic_load_n(&ws[1], __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE)) break;
      if ((i & 255u) == 255u && (__builtin_amdgcn_s_sendmsg_rtnl(0x83) - t0) > MK_TIMEOUT_TICKS) break;
      if (pf) {
        const u32 c = __builtin_amdgcn_readfirstlane(
            __scoped_atomic_fetch_add(cur, MK_PFCHUNK, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE));
        if (c >= cap) pf = 0u;
        else
#if __has_builtin(__builtin_amdgcn_s_prefetch_data) /* clang 19+ */
          for (u32 o = c; o < c + MK_PFCHUNK && o < cap; o += 256u) __builtin_amdgcn_s_prefetch_data(pa + o, 31);
#else
          (void)pa;
#endif
      }
    }
    if (!r) __scoped_atomic_store_n(&ws[1], 1u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
    mk_ok = r;
  }
  barrier();
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
  return (int)mk_ok;
}
static inline int mk_grid_sync(G u32 *ws, u32 target) { return mk_grid_sync_pf(ws, target, ws, 0, 0u); }

/* Probe: n GEMVs (MAT_Q4K) one after another in one launch, a grid barrier
 * between two. d: n descriptors of 8 words {qw lo, qw hi, qs lo, qs hi,
 * y lo, y hi, rows, nb}; all read the activations xq. */
KERNEL ie_mk_gemv_chain(const G u32 *d, u32 n, const G u8 *xq, G u32 *ws) {
  const u32 np = __builtin_amdgcn_grid_size_x() / 256u;
  for (u32 i = 0; i < n; i++) {
    const G u32 *e = d + 8u * i;
    const G u32 *qw = (const G u32 *)(((unsigned long)e[1] << 32) | e[0]);
    const G u16 *qs = (const G u16 *)(((unsigned long)e[3] << 32) | e[2]);
    G float *y = (G float *)(((unsigned long)e[5] << 32) | e[4]);
    const u32 rows = e[6], nb = e[7], ng = ie_gemv_ngroups(rows);
    for (u32 g = wgid(); g < ng; g += np) gemv_q4kq8_rows(g, qw, qs, xq, y, rows, nb, 0, 0);
    if (i + 1u < n && !mk_grid_sync(ws, np * (i + 1u))) return;
  }
}

/* MAT_Q4K for T <= 16 tokens: 4 rows per wave (as ie_gemv_q8q8_tr); per
 * (row, token) the arithmetic and order of ie_gemv_q4kq8 (bitwise equal). */
#define Q4K_TR_BODY(QR, QT, QU) \
_Pragma("clang fp contract(off)") \
  const u32 r0 = (wgid() * 8u + (tid() >> 5)) * QR, l = lane(); \
  if (r0 >= rows) return; \
  u32 xso_ = xs, yso_ = ys, rso_ = rs; \
  if ((QT) > 8u) __asm__ volatile("" : "+v"(xso_), "+v"(yso_), "+v"(rso_)); \
  float acc[QR][QT]; \
_Pragma("unroll") \
  for (u32 q = 0; q < QR; q++) \
_Pragma("unroll") \
    for (u32 j = 0; j < QT; j++) acc[q][j] = 0.0f; \
  for (u32 t = 0; ie_lane_blk(l, t) < nb; t += QU) { \
_Pragma("unroll") \
  for (u32 u = 0; u < QU; u++) { /* QU blocks: the loads of all go out first */ \
    const int okb = ie_lane_blk(l, t + u) < nb; \
    const u32 b = okb ? ie_lane_blk(l, t + u) : ie_lane_blk(l, t); \
    /* per row, once per block: the 32 weights as int8 words (weight j = \
     * byte j % 4 of word j / 4, as the activations) and the two scales */ \
    u32 wv[QR][8]; \
    float sc[QR], mm[QR]; \
    if (!okb) continue; /* past nb (only some lanes, at the end) */ \
_Pragma("unroll") \
    for (u32 q = 0; q < QR; q++) { \
      const u32 r = r0 + q < rows ? r0 + q : r0; /* a row past the end: row r0 again, not stored */ \
      const u32x4 w4 = *(const G u32x4 *)(qw + ie_q4_dst_word(r, b, 0u, nb)); \
      const u32 x4[4] = {w4.x, w4.y, w4.z, w4.w}; \
_Pragma("unroll") \
      for (u32 k = 0; k < 4u; k++) wv[q][2u * k] = ie_q4k_lo(x4[k]), wv[q][2u * k + 1u] = ie_q4k_hi(x4[k]); /* once per block */ \
      const u32 sm = qs[ie_q4k_sm(r, b, nb)]; \
      const u32 dd = ie_q4k_dd(rows, r, b, nb); \
      sc[q] = (float)((const G f16 *)qs)[dd] * (float)(sm & 63u); \
      mm[q] = (float)((const G f16 *)qs)[dd + 1u] * (float)(sm >> 8); \
    } \
_Pragma("unroll") \
    for (u32 j = 0; j < QT; j++) { \
      if (j < T) { /* uniform */ \
        const G u8 *xj = xq + (unsigned long)j * xso_; \
        const G u32 *aw = (const G u32 *)xj; \
        const u32x4 a0 = *(const G u32x4 *)(aw + b * 8u), a1 = *(const G u32x4 *)(aw + b * 8u + 4u); \
        const float da = ((const G float *)(xj + 32u * nb))[b]; \
        const int as = (int)((const G u32 *)(xj + 36u * nb))[b]; \
        const float xa = da * (float)as; /* per token: shared by the rows */ \
        const u32 av[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w}; \
_Pragma("unroll") \
        for (u32 q = 0; q < QR; q++) { \
          const Mem um = {wv[q]}, am = {av}; \
          const int dq = (int)ie_q4k_dot_u(um, 0u, am, 0u); /* sum q a (laws q4k_dot_u, q4k_dot) */ \
          acc[q][j] = __builtin_fmaf(-mm[q], xa, __builtin_fmaf(sc[q] * (float)dq, da, acc[q][j])); \
        } \
      } \
    } \
  } \
  } \
_Pragma("unroll") \
  for (u32 q = 0; q < QR; q++) { \
    const u32 r = r0 + q; \
_Pragma("unroll") \
    for (u32 j = 0; j < QT; j++) { \
      if (j < T) { \
        const float v = wave_tree_f(acc[q][j]); \
        if (l == 0u && r < rows) y[(unsigned long)j * yso_ + r] = epilogue(v, r, bias, res ? res + (unsigned long)j * rso_ : res); \
      } \
    } \
  }
#define Q4K_TS_BODY(QR, QT, QU, TS) \
_Pragma("clang fp contract(off)") \
  const u32 r0 = (wgid() * (8u / TS) + (tid() >> 5) / TS) * QR, l = lane(); \
  if (r0 >= rows) return; \
  u32 SK_; \
  { /* every wave computes qn_ = ceil(T / TS) tokens (the waves of a row group then read the same weights in step, \
     * the second from the cache: 4 + 2 tokens measured slower than 4 + 4); it owns tokens own_ .. own_ + qn_ - 1; the \
     * last wave starts at T - qn_ instead (it computes some tokens of the wave before again: the same arithmetic) \
     * and stores only its own (SK_: the ones it skips) */ \
    const u32 qn_ = (T + TS - 1u) / TS, own_ = ((tid() >> 5) % TS) * qn_; \
    if (own_ >= T) return; \
    const u32 j0_ = own_ < T - qn_ ? own_ : T - qn_; \
    SK_ = own_ - j0_; \
    xq += j0_ * xs, y += j0_ * ys, res = res ? res + j0_ * rs : res, T = qn_; } \
  if (T == 0u) return; \
  float acc[QR][QT]; \
_Pragma("unroll") \
  for (u32 q = 0; q < QR; q++) \
_Pragma("unroll") \
    for (u32 j = 0; j < QT; j++) acc[q][j] = 0.0f; \
  for (u32 t = 0; ie_lane_blk(l, t) < nb; t += QU) { \
_Pragma("unroll") \
  for (u32 u = 0; u < QU; u++) { /* QU blocks: the loads of all go out first */ \
    const int okb = ie_lane_blk(l, t + u) < nb; \
    const u32 b = okb ? ie_lane_blk(l, t + u) : ie_lane_blk(l, t); \
    /* per row, once per block: the 32 weights as int8 words (weight j = \
     * byte j % 4 of word j / 4, as the activations) and the two scales */ \
    u32 wv[QR][8]; \
    float sc[QR], mm[QR]; \
    if (!okb) continue; /* past nb (only some lanes, at the end) */ \
_Pragma("unroll") \
    for (u32 q = 0; q < QR; q++) { \
      const u32 r = r0 + q < rows ? r0 + q : r0; /* a row past the end: row r0 again, not stored */ \
      const u32x4 w4 = *(const G u32x4 *)(qw + ie_q4_dst_word(r, b, 0u, nb)); \
      const u32 x4[4] = {w4.x, w4.y, w4.z, w4.w}; \
_Pragma("unroll") \
      for (u32 k = 0; k < 4u; k++) wv[q][2u * k] = ie_q4k_lo(x4[k]), wv[q][2u * k + 1u] = ie_q4k_hi(x4[k]); /* once per block */ \
      const u32 sm = qs[ie_q4k_sm(r, b, nb)]; \
      const u32 dd = ie_q4k_dd(rows, r, b, nb); \
      sc[q] = (float)((const G f16 *)qs)[dd] * (float)(sm & 63u); \
      mm[q] = (float)((const G f16 *)qs)[dd + 1u] * (float)(sm >> 8); \
    } \
_Pragma("unroll") \
    for (u32 j = 0; j < QT; j++) { \
      if (j < T) { /* uniform */ \
        const G u8 *xj = xq + j * xs; \
        const G u32 *aw = (const G u32 *)xj; \
        const u32x4 a0 = *(const G u32x4 *)(aw + b * 8u), a1 = *(const G u32x4 *)(aw + b * 8u + 4u); \
        const float da = ((const G float *)(xj + 32u * nb))[b]; \
        const int as = (int)((const G u32 *)(xj + 36u * nb))[b]; \
        const float xa = da * (float)as; /* per token: shared by the rows */ \
        const u32 av[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w}; \
_Pragma("unroll") \
        for (u32 q = 0; q < QR; q++) { \
          const Mem um = {wv[q]}, am = {av}; \
          const int dq = (int)ie_q4k_dot_u(um, 0u, am, 0u); /* sum q a (laws q4k_dot_u, q4k_dot) */ \
          acc[q][j] = __builtin_fmaf(-mm[q], xa, __builtin_fmaf(sc[q] * (float)dq, da, acc[q][j])); \
        } \
      } \
    } \
  } \
  } \
_Pragma("unroll") \
  for (u32 q = 0; q < QR; q++) { \
    const u32 r = r0 + q; \
_Pragma("unroll") \
    for (u32 j = 0; j < QT; j++) { \
      if (j < T && j >= SK_) { \
        const float v = wave_tree_f(acc[q][j]); \
        if (l == 0u && r < rows) y[j * ys + r] = epilogue(v, r, bias, res ? res + j * rs : res); \
      } \
    } \
  }
/* 6 <= T <= 8 tokens split over 2 waves of the workgroup (4 tokens per
 * wave): 8 rows per wave, 32 rows per workgroup, twice the workgroups of
 * ie_gemv_q4kq8_tr8 (more waves in flight: 6 to 14% faster at T = 8 on the
 * shapes of Qwen3.8-27B). The two waves of a row group read the same
 * weights (the second from the cache). Per (row, token) the order of
 * ie_gemv_q4kq8 (bitwise equal). */
KERNEL_HEAVY ie_gemv_q4kq8_ts2(const G u32 *qw, const G u16 *qs, const G u8 *xq, G float *y, u32 rows, u32 nb,
                         const G float *bias, const G float *res, u32 T, u32 xs, u32 ys, u32 rs) {
  Q4K_TS_BODY(8u, 4u, 1u, 2u)
}
KERNEL_HEAVY ie_gemv_q4kq8_tr(const G u32 *qw, const G u16 *qs, const G u8 *xq, G float *y, u32 rows, u32 nb,
                        const G float *bias, const G float *res, u32 T, u32 xs, u32 ys, u32 rs) {
#ifdef MKS_INKLING_VER
  for (u32 T_rem_ = T; T_rem_ > 0u; ) {
    T = T_rem_ < 8u ? T_rem_ : 8u;
    {
      Q4K_TR_BODY(4u, 8u, 1u)
    }
    if (T_rem_ <= 8u) break;
    T_rem_ -= 8u;
    xq += 8ul * xs;
    y += 8ul * ys;
    if (res) res += 8ul * rs;
  }
#else
  Q4K_TR_BODY(4u, 16u, 2u)
#endif
}
/* 9 <= T <= 16 (a verify of up to 15 drafts): 8 rows per wave as ie_gemv_q4kq8_ts2, the tokens split over 2
 * waves of 8 (ts16) or 4 waves of 4 (ts4: 16 rows per workgroup). ie_gemv_q4kq8_tr (4 rows per wave) loads the
 * activations of all 16 tokens for every 4 rows: at 16 tokens those loads, not the weights, set its speed.
 * Per (row, token) the order of ie_gemv_q4kq8 (bitwise equal). */
KERNEL_HEAVY ie_gemv_q4kq8_ts16(const G u32 *qw, const G u16 *qs, const G u8 *xq, G float *y, u32 rows, u32 nb,
                          const G float *bias, const G float *res, u32 T, u32 xs, u32 ys, u32 rs) {
  Q4K_TS_BODY(8u, 8u, 1u, 2u)
}
KERNEL_HEAVY ie_gemv_q4kq8_ts4(const G u32 *qw, const G u16 *qs, const G u8 *xq, G float *y, u32 rows, u32 nb,
                         const G float *bias, const G float *res, u32 T, u32 xs, u32 ys, u32 rs) {
  Q4K_TS_BODY(8u, 4u, 1u, 4u)
}
/* T <= 8 (speculative verify): 8 rows per wave, half the activation loads per weight byte */
KERNEL_HEAVY ie_gemv_q4kq8_tr8(const G u32 *qw, const G u16 *qs, const G u8 *xq, G float *y, u32 rows, u32 nb,
                         const G float *bias, const G float *res, u32 T, u32 xs, u32 ys, u32 rs) {
  Q4K_TR_BODY(8u, 8u, 1u)
}

/* y = W x: W is MAT_Q6K (GGUF Q6_K repacked, src/model.h), x is Q8. The
 * same grid, lanes and reduction as ie_gemv_q4q8. Per sub-block b: the half
 * dot products d0, d1 (ie_q6k_dots, law q6k_dots: the q - 32 bytes, signed dot4), then
 *   acc = fma(fma(d sc1, d1, (d sc0) d0), da, acc)
 * (explicit fma: the same in ie_gemv_q6kq8_tr and the CPU). */
static inline void gemv_q6kq8_rows(u32 g, const G u32 *qw, const G u16 *qs, const G u8 *xq, G float *y, u32 rows, u32 nb,
                                   const G float *bias, const G float *res) {
#pragma clang fp contract(off)
  const u32 r = ie_gemv_row(g, tid() >> 5), l = lane();
  if (r < rows) {
    const G u32 *aw = (const G u32 *)xq;
    const G float *da = (const G float *)(xq + 32u * nb);
    float acc = 0.0f;
    for (u32 t = 0; ie_lane_blk(l, t) < nb; t += GEMV_U) {
      u32x4 w4[GEMV_U], a0[GEMV_U], a1[GEMV_U];
      u32 h0[GEMV_U], h1[GEMV_U], sc[GEMV_U];
      float dv[GEMV_U], dav[GEMV_U];
      int ok[GEMV_U];
      for (u32 k = 0; k < GEMV_U; k++) { /* all loads of the step first */
        ok[k] = ie_lane_blk(l, t + k) < nb;
        const u32 b = ok[k] ? ie_lane_blk(l, t + k) : ie_lane_blk(l, t);
        w4[k] = *(const G u32x4 *)(qw + ie_q4_dst_word(r, b, 0u, nb));
        const u32 hb = ie_q6k_hw(rows, r, b, 0u, nb);
        h0[k] = qw[hb], h1[k] = qw[hb + 1u];
        a0[k] = *(const G u32x4 *)(aw + b * 8u);
        a1[k] = *(const G u32x4 *)(aw + b * 8u + 4u);
        sc[k] = qs[ie_q6k_sc(r, b, nb)];
        dv[k] = (float)((const G f16 *)qs)[ie_q6k_d(rows, r, b, nb)];
        dav[k] = da[b];
      }
      for (u32 k = 0; k < GEMV_U; k++) {
        const u32 wq[4] = {w4[k].x, w4[k].y, w4[k].z, w4[k].w}, hq[2] = {h0[k], h1[k]};
        const u32 av[8] = {a0[k].x, a0[k].y, a0[k].z, a0[k].w, a1[k].x, a1[k].y, a1[k].z, a1[k].w};
        const Mem qm = {wq}, hm = {hq}, am = {av};
        const int d0 = (int)ie_q6k_dots(qm, 0u, hm, 0u, am, 0u, 0u); /* law q6k_dots */
        const int d1 = (int)ie_q6k_dots(qm, 0u, hm, 1u, am, 0u, 1u);
        const float s0 = dv[k] * (float)(int)(signed char)(sc[k] & 255u), s1 = dv[k] * (float)(int)(signed char)(sc[k] >> 8);
        const float a2 = __builtin_fmaf(__builtin_fmaf(s1, (float)d1, s0 * (float)d0), dav[k], acc);
        acc = ok[k] ? a2 : acc;
      }
    }
    acc = wave_tree_f(acc);
    if (l == 0u) y[r] = epilogue(acc, r, bias, res);
  }
}
KERNEL ie_gemv_q6kq8(const G u32 *qw, const G u16 *qs, const G u8 *xq, G float *y, u32 rows, u32 nb,
                     const G float *bias, const G float *res, const G float *nw, G float *ny, G u8 *nq, float eps,
                     G u32 *count) {
  gemv_q6kq8_rows(wgid(), qw, qs, xq, y, rows, nb, bias, res);
  if (nw) gemv_norm_tail(y, rows, nw, ny, nq, eps, count);
}

/* MAT_Q6K for T <= QT tokens, QR rows per wave (as the Q4K _tr kernels):
 * per (row, token) the arithmetic and order of ie_gemv_q6kq8 (bitwise
 * equal). The q - 32 bytes of a row are common to the tokens: computed once. */
#define Q6K_TR_BODY(QR, QT) \
  _Pragma("clang fp contract(off)") \
  const u32 r0 = (wgid() * 8u + (tid() >> 5)) * QR, l = lane(); \
  if (r0 >= rows) return; \
  float acc[QR][QT]; \
  _Pragma("unroll") for (u32 q = 0; q < QR; q++) \
    _Pragma("unroll") for (u32 j = 0; j < QT; j++) acc[q][j] = 0.0f; \
  for (u32 t = 0; ie_lane_blk(l, t) < nb; t++) { \
    const u32 b = ie_lane_blk(l, t); \
    u32 sv[QR][2][4]; /* the q - 32 words of each half, made once per block */ \
    float s0[QR], s1[QR]; \
    _Pragma("unroll") for (u32 q = 0; q < QR; q++) { \
      const u32 r = r0 + q < rows ? r0 + q : r0; /* a row past the end: row r0 again, not stored */ \
      const u32x4 w4 = *(const G u32x4 *)(qw + ie_q4_dst_word(r, b, 0u, nb)); \
      const u32 x4[4] = {w4.x, w4.y, w4.z, w4.w}; \
      const u32 hb = ie_q6k_hw(rows, r, b, 0u, nb); \
      const u32 hq[2] = {qw[hb], qw[hb + 1u]}; \
      _Pragma("unroll") for (u32 hh = 0; hh < 2u; hh++) \
        _Pragma("unroll") for (u32 k = 0; k < 4u; k++) sv[q][hh][k] = ie_q6k_sw(x4[k], hq[hh], hh, k); \
      const u32 sc = qs[ie_q6k_sc(r, b, nb)]; \
      const float d = (float)((const G f16 *)qs)[ie_q6k_d(rows, r, b, nb)]; \
      s0[q] = d * (float)(int)(signed char)(sc & 255u), s1[q] = d * (float)(int)(signed char)(sc >> 8); \
    } \
    _Pragma("unroll") for (u32 j = 0; j < QT; j++) { \
      if (j < T) { /* uniform */ \
        const G u8 *xj = xq + j * xs; \
        const G u32 *aw = (const G u32 *)xj; \
        const u32x4 a0 = *(const G u32x4 *)(aw + b * 8u), a1 = *(const G u32x4 *)(aw + b * 8u + 4u); \
        const float da = ((const G float *)(xj + 32u * nb))[b]; \
        const u32 av[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w}; \
        const Mem am = {av}; \
        _Pragma("unroll") for (u32 q = 0; q < QR; q++) { \
          const Mem s0m = {sv[q][0]}, s1m = {sv[q][1]}; \
          const int d0 = (int)ie_q6k_dots_s(s0m, 0u, am, 0u, 0u); /* laws q6k_dots_s, q6k_dots */ \
          const int d1 = (int)ie_q6k_dots_s(s1m, 0u, am, 0u, 1u); \
          acc[q][j] = __builtin_fmaf(__builtin_fmaf(s1[q], (float)d1, s0[q] * (float)d0), da, acc[q][j]); \
        } \
      } \
    } \
  } \
  _Pragma("unroll") for (u32 q = 0; q < QR; q++) { \
    const u32 r = r0 + q; \
    _Pragma("unroll") for (u32 j = 0; j < QT; j++) { \
      if (j < T) { \
        const float v = wave_tree_f(acc[q][j]); \
        if (l == 0u && r < rows) y[j * ys + r] = epilogue(v, r, bias, res ? res + j * rs : res); \
      } \
    } \
  }
KERNEL_HEAVY ie_gemv_q6kq8_tr(const G u32 *qw, const G u16 *qs, const G u8 *xq, G float *y, u32 rows, u32 nb,
                        const G float *bias, const G float *res, u32 T, u32 xs, u32 ys, u32 rs) {
#ifdef MKS_INKLING_VER
  for (u32 T_rem_ = T; T_rem_ > 0u; ) {
    T = T_rem_ < 8u ? T_rem_ : 8u;
    {
      Q6K_TR_BODY(4u, 8u)
    }
    if (T_rem_ <= 8u) break;
    T_rem_ -= 8u;
    xq += 8ul * xs;
    y += 8ul * ys;
    if (res) res += 8ul * rs;
  }
#else
  Q6K_TR_BODY(4u, 16u)
#endif
}
KERNEL_HEAVY ie_gemv_q6kq8_tr8(const G u32 *qw, const G u16 *qs, const G u8 *xq, G float *y, u32 rows, u32 nb,
                         const G float *bias, const G float *res, u32 T, u32 xs, u32 ys, u32 rs) {
  Q6K_TR_BODY(8u, 8u)
}
#define Q6K_TS_BODY(QR, QT, TS) \
  _Pragma("clang fp contract(off)") \
  const u32 r0 = (wgid() * (8u / TS) + (tid() >> 5) / TS) * QR, l = lane(); \
  if (r0 >= rows) return; \
  u32 SK_; \
  { /* every wave computes qn_ = ceil(T / TS) tokens (the waves of a row group then read the same weights in step, \
     * the second from the cache: 4 + 2 tokens measured slower than 4 + 4); it owns tokens own_ .. own_ + qn_ - 1; the \
     * last wave starts at T - qn_ instead (it computes some tokens of the wave before again: the same arithmetic) \
     * and stores only its own (SK_: the ones it skips) */ \
    const u32 qn_ = (T + TS - 1u) / TS, own_ = ((tid() >> 5) % TS) * qn_; \
    if (own_ >= T) return; \
    const u32 j0_ = own_ < T - qn_ ? own_ : T - qn_; \
    SK_ = own_ - j0_; \
    xq += j0_ * xs, y += j0_ * ys, res = res ? res + j0_ * rs : res, T = qn_; } \
  if (T == 0u) return; \
  float acc[QR][QT]; \
  _Pragma("unroll") for (u32 q = 0; q < QR; q++) \
    _Pragma("unroll") for (u32 j = 0; j < QT; j++) acc[q][j] = 0.0f; \
  for (u32 t = 0; ie_lane_blk(l, t) < nb; t++) { \
    const u32 b = ie_lane_blk(l, t); \
    u32 sv[QR][2][4]; /* the q - 32 words of each half, made once per block */ \
    float s0[QR], s1[QR]; \
    _Pragma("unroll") for (u32 q = 0; q < QR; q++) { \
      const u32 r = r0 + q < rows ? r0 + q : r0; /* a row past the end: row r0 again, not stored */ \
      const u32x4 w4 = *(const G u32x4 *)(qw + ie_q4_dst_word(r, b, 0u, nb)); \
      const u32 x4[4] = {w4.x, w4.y, w4.z, w4.w}; \
      const u32 hb = ie_q6k_hw(rows, r, b, 0u, nb); \
      const u32 hq[2] = {qw[hb], qw[hb + 1u]}; \
      _Pragma("unroll") for (u32 hh = 0; hh < 2u; hh++) \
        _Pragma("unroll") for (u32 k = 0; k < 4u; k++) sv[q][hh][k] = ie_q6k_sw(x4[k], hq[hh], hh, k); \
      const u32 sc = qs[ie_q6k_sc(r, b, nb)]; \
      const float d = (float)((const G f16 *)qs)[ie_q6k_d(rows, r, b, nb)]; \
      s0[q] = d * (float)(int)(signed char)(sc & 255u), s1[q] = d * (float)(int)(signed char)(sc >> 8); \
    } \
    _Pragma("unroll") for (u32 j = 0; j < QT; j++) { \
      if (j < T) { /* uniform */ \
        const G u8 *xj = xq + j * xs; \
        const G u32 *aw = (const G u32 *)xj; \
        const u32x4 a0 = *(const G u32x4 *)(aw + b * 8u), a1 = *(const G u32x4 *)(aw + b * 8u + 4u); \
        const float da = ((const G float *)(xj + 32u * nb))[b]; \
        const u32 av[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w}; \
        const Mem am = {av}; \
        _Pragma("unroll") for (u32 q = 0; q < QR; q++) { \
          const Mem s0m = {sv[q][0]}, s1m = {sv[q][1]}; \
          const int d0 = (int)ie_q6k_dots_s(s0m, 0u, am, 0u, 0u); /* laws q6k_dots_s, q6k_dots */ \
          const int d1 = (int)ie_q6k_dots_s(s1m, 0u, am, 0u, 1u); \
          acc[q][j] = __builtin_fmaf(__builtin_fmaf(s1[q], (float)d1, s0[q] * (float)d0), da, acc[q][j]); \
        } \
      } \
    } \
  } \
  _Pragma("unroll") for (u32 q = 0; q < QR; q++) { \
    const u32 r = r0 + q; \
    _Pragma("unroll") for (u32 j = 0; j < QT; j++) { \
      if (j < T && j >= SK_) { \
        const float v = wave_tree_f(acc[q][j]); \
        if (l == 0u && r < rows) y[j * ys + r] = epilogue(v, r, bias, res ? res + j * rs : res); \
      } \
    } \
  }
/* 6 <= T <= 8: the tokens split over 2 waves (as ie_gemv_q4kq8_ts2); bitwise equal to ie_gemv_q6kq8 */
KERNEL_HEAVY ie_gemv_q6kq8_ts2(const G u32 *qw, const G u16 *qs, const G u8 *xq, G float *y, u32 rows, u32 nb,
                         const G float *bias, const G float *res, u32 T, u32 xs, u32 ys, u32 rs) {
  Q6K_TS_BODY(8u, 4u, 2u)
}
/* 9 <= T <= 16: as ie_gemv_q4kq8_ts16 / _ts4; bitwise equal to ie_gemv_q6kq8 */
KERNEL_HEAVY ie_gemv_q6kq8_ts16(const G u32 *qw, const G u16 *qs, const G u8 *xq, G float *y, u32 rows, u32 nb,
                          const G float *bias, const G float *res, u32 T, u32 xs, u32 ys, u32 rs) {
  Q6K_TS_BODY(8u, 8u, 2u)
}
KERNEL_HEAVY ie_gemv_q6kq8_ts4(const G u32 *qw, const G u16 *qs, const G u8 *xq, G float *y, u32 rows, u32 nb,
                         const G float *bias, const G float *res, u32 T, u32 xs, u32 ys, u32 rs) {
  Q6K_TS_BODY(8u, 4u, 4u)
}

/* y = W x: W is Q8_0 (GPU layout: 8 int8 words per block in qw, f16 scales
 * qs), x is Q8. The same grid, lane split and reduction as ie_gemv_q4q8;
 * the block dot product is ie_q8q8_block (8 v_dot4_i32_iu8, both signed). */
/* tiled: the weights in the tiled layout (ie_q8t_blk); 0 for every caller but ie_gexp */
static inline __attribute__((always_inline)) void gemv_q8q8_rows_t(u32 g, const G u32 *qw, const G f16 *qs, const G u8 *xq,
                                                                   G float *y, u32 rows, u32 nb, const G float *bias,
                                                                   const G float *res, u32 tiled) {
  const u32 r = ie_gemv_row(g, tid() >> 5), l = lane();
  if (r < rows) {
    const G u32 *aw = (const G u32 *)xq;
    const G float *da = (const G float *)(xq + 32u * nb);
    float acc = 0.0f;
    for (u32 t = 0; ie_lane_blk(l, t) < nb; t += GEMV_U) {
      u32x4 w0[GEMV_U], w1[GEMV_U], a0[GEMV_U], a1[GEMV_U];
      float sc[GEMV_U];
      int ok[GEMV_U];
      for (u32 k = 0; k < GEMV_U; k++) {
        ok[k] = ie_lane_blk(l, t + k) < nb;
        const u32 b = ok[k] ? ie_lane_blk(l, t + k) : ie_lane_blk(l, t);
        /* two 128-bit loads of the 8 weight words, two of the 8 activation words */
        const u32 bi = tiled ? ie_q8t_blk(r, b, nb) : ie_q8_dst_scale(r, b, nb);
        const G u32 *wp = qw + bi * 8u;
        w0[k] = *(const G u32x4 *)wp;
        w1[k] = *(const G u32x4 *)(wp + 4u);
        a0[k] = *(const G u32x4 *)(aw + b * 8u);
        a1[k] = *(const G u32x4 *)(aw + b * 8u + 4u);
        sc[k] = (float)qs[bi] * da[b];
      }
      for (u32 k = 0; k < GEMV_U; k++) {
        const u32 wq[8] = {w0[k].x, w0[k].y, w0[k].z, w0[k].w, w1[k].x, w1[k].y, w1[k].z, w1[k].w};
        const u32 av[8] = {a0[k].x, a0[k].y, a0[k].z, a0[k].w, a1[k].x, a1[k].y, a1[k].z, a1[k].w};
        const Mem qm = {wq}, am = {av};
        const int dot = (int)ie_q8q8_block(qm, 0u, am, 0u);
        acc += ok[k] ? sc[k] * (float)dot : 0.0f;
      }
    }
    acc = wave_tree_f(acc);
    if (l == 0u) y[r] = epilogue(acc, r, bias, res);
  }
}
static inline void gemv_q8q8_rows(u32 g, const G u32 *qw, const G f16 *qs, const G u8 *xq, G float *y, u32 rows, u32 nb,
                                   const G float *bias, const G float *res) {
  gemv_q8q8_rows_t(g, qw, qs, xq, y, rows, nb, bias, res, 0u);
}
KERNEL ie_gemv_q8q8(const G u32 *qw, const G f16 *qs, const G u8 *xq, G float *y, u32 rows, u32 nb,
                     const G float *bias, const G float *res, const G float *nw, G float *ny, G u8 *nq, float eps,
                     G u32 *count) {
  gemv_q8q8_rows(wgid(), qw, qs, xq, y, rows, nb, bias, res);
  if (nw) gemv_norm_tail(y, rows, nw, ny, nq, eps, count);
}

/* ie_gemv_q8q8 with GX_R rows per wave (1, 2 or 4), bitwise its result. In ie_gemv_q8q8 a row has 32 lanes; lane L
 * sums blocks L, L + 32, ... in order, then wave_tree_f adds the lanes: level 1 lane i + lane i + 16, then i + 8,
 * 4, 2, 1 (lane 0 keeps the sum). Here a row has 32 / GX_R lanes, and lane p keeps the sums of the "lanes"
 * L = p + (32 / GX_R) j (j < GX_R) of ie_gemv_q8q8 in acc[j]; the tree levels that join lanes of one physical lane
 * are additions in the lane, the others DPP row_xmask exchanges in the row's lane group. So with few blocks per row
 * (nb / 32 small) no lane idles, and a wave has GX_R rows of loads in flight. Each lane loads GX_U blocks before
 * its first dot product. Grid-stride: wave w of the launch does row groups w, w + 8 ngroups, ...; a grid of
 * one workgroup per WGP (fewer concurrent row streams) reads long rows faster than one wave per row group (hip.c,
 * gemv_x_groups). */
#ifndef GX_R
#define GX_R 1u
#endif
/* the weights as nontemporal loads: on gfx11 they do not allocate in the MALL, which keeps what ie_pf_run put there
 * (decode 21.3 -> 20.9 ms/token without the prefetch, 20.1 -> 19.8 with it) */
#define GX_WLD(p) __builtin_nontemporal_load((const G u32x4 *)(p))
#ifndef GX_U
#define GX_U 4u
#endif
static inline float gx_xor(float v, u32 m) { /* the value of lane (this lane ^ m), m < 16 */
  switch (m) {
    case 8: return I2F(__builtin_amdgcn_update_dpp(0, F2I(v), 0x168, 0xF, 0xF, true));
    case 4: return I2F(__builtin_amdgcn_update_dpp(0, F2I(v), 0x164, 0xF, 0xF, true));
    case 2: return I2F(__builtin_amdgcn_update_dpp(0, F2I(v), 0x162, 0xF, 0xF, true));
    default: return I2F(__builtin_amdgcn_update_dpp(0, F2I(v), 0x161, 0xF, 0xF, true));
  }
}
KERNEL ie_gemv_q8q8_x(const G u32 *qw, const G f16 *qs, const G u8 *xq, G float *y, u32 rows, u32 nb,
                      const G float *bias, const G float *res, G unsigned long *pfc) {
#pragma clang fp contract(off) /* the rounding of ie_gemv_q8q8 */
  if (pfc && wgid() == 0u && tid() == 0u) __atomic_store_n(pfc, (unsigned long)qw, __ATOMIC_RELAXED); /* ie_pf_run */
  const u32 lpr = 32u / GX_R, l = lane(), p = l % lpr;
  const G u32 *aw = (const G u32 *)xq;
  const G float *da = (const G float *)(xq + 32u * nb);
  const u32 nt = (nb + 31u) >> 5; /* blocks of lane 0 of ie_gemv_q8q8 */
  const u32 wstep = ngroups_x() * 8u;
  for (u32 wv = wgid() * 8u + (tid() >> 5); wv * GX_R < rows; wv += wstep) {
  const u32 r = wv * GX_R + l / lpr, rr = r < rows ? r : rows - 1u;
  float acc[GX_R];
#pragma unroll
  for (u32 j = 0; j < GX_R; j++) acc[j] = 0.0f;
  for (u32 t0 = 0; t0 < nt; t0 += GX_U / GX_R) {
    u32x4 w0[GX_U], w1[GX_U], a0[GX_U], a1[GX_U];
    float sc[GX_U];
    int ok[GX_U];
#pragma unroll
    for (u32 k = 0; k < GX_U; k++) { /* block (t0 + k / GX_R) of lane p + lpr (k % GX_R) */
      const u32 b = p + lpr * (k % GX_R) + 32u * (t0 + k / GX_R);
      ok[k] = b < nb;
      const u32 bb = ok[k] ? b : p;
      const G u32 *wp = qw + ie_q8_dst_word(rr, bb, 0u, nb);
      w0[k] = GX_WLD(wp);
      w1[k] = GX_WLD(wp + 4u);
      a0[k] = *(const G u32x4 *)(aw + bb * 8u);
      a1[k] = *(const G u32x4 *)(aw + bb * 8u + 4u);
      sc[k] = (float)qs[ie_q8_dst_scale(rr, bb, nb)] * da[bb];
    }
#pragma unroll
    for (u32 k = 0; k < GX_U; k++) {
      const u32 wq[8] = {w0[k].x, w0[k].y, w0[k].z, w0[k].w, w1[k].x, w1[k].y, w1[k].z, w1[k].w};
      const u32 av[8] = {a0[k].x, a0[k].y, a0[k].z, a0[k].w, a1[k].x, a1[k].y, a1[k].z, a1[k].w};
      const Mem qm = {wq}, am = {av};
      const int dot = (int)ie_q8q8_block(qm, 0u, am, 0u);
      if (ok[k]) acc[k % GX_R] = acc[k % GX_R] + sc[k] * (float)dot;
    }
  }
  /* the tree: lanes L and L + 16 (and for GX_R = 4 then L and L + 8) are in one physical lane */
  float v;
  if (GX_R == 1u) v = wave_tree_f(acc[0]);
  else {
    v = GX_R == 2u ? acc[0] + acc[GX_R - 1u] : (acc[0] + acc[GX_R / 2u]) + (acc[1] + acc[GX_R - 1u]);
    for (u32 m = lpr >> 1; m >= 1u; m >>= 1) v += gx_xor(v, m);
  }
  if (p == 0u && r < rows) y[r] = epilogue(v, r, bias, res);
  }
}


/* Multi-token grid-stride nontemporal Q8 GEMV for speculative verify (T=2..8 and T=9..16):
 * same 20-WG (1/WGP) grid-stride + GX_WLD nontemporal weight streaming as ie_gemv_q8q8_x, reading each
 * weight block once across all T tokens (L1/L2 resident). Bitwise identical to ie_gemv_q8q8_t / _tr. */
static inline __attribute__((always_inline)) void gemv_q8_xt_body(const G u32 *qw, const G f16 *qs, const G u8 *xq,
                                                                  G float *y, u32 rows, u32 nb, const G float *bias,
                                                                  const G float *res, u32 T, u32 xs, u32 ys, u32 rs,
                                                                  const u32 TMAX) {
#pragma clang fp contract(off)
  const u32 l = lane(), wstep = ngroups_x() * 8u;
  for (u32 r = wgid() * 8u + (tid() >> 5); r < rows; r += wstep) {
    float acc[16];
#pragma unroll
    for (u32 t = 0; t < TMAX; t++) acc[t] = 0.0f;
    for (u32 b0 = 0; b0 < nb; b0 += 64u) {
      const u32 b_0 = b0 + l, b_1 = b0 + 32u + l;
      const int ok0 = b_0 < nb, ok1 = b_1 < nb;
      const u32 bb0 = ok0 ? b_0 : 0u, bb1 = ok1 ? b_1 : 0u;
      const G u32 *wp0 = qw + ie_q8_dst_word(r, bb0, 0u, nb);
      const G u32 *wp1 = qw + ie_q8_dst_word(r, bb1, 0u, nb);
      const u32x4 w00 = GX_WLD(wp0), w01 = GX_WLD(wp0 + 4u);
      const u32x4 w10 = ok1 ? GX_WLD(wp1) : (u32x4)(0u);
      const u32x4 w11 = ok1 ? GX_WLD(wp1 + 4u) : (u32x4)(0u);
      const float sw0 = ok0 ? (float)qs[ie_q8_dst_scale(r, bb0, nb)] : 0.0f;
      const float sw1 = ok1 ? (float)qs[ie_q8_dst_scale(r, bb1, nb)] : 0.0f;
      const u32 wq0[8] = {w00.x, w00.y, w00.z, w00.w, w01.x, w01.y, w01.z, w01.w};
      const u32 wq1[8] = {w10.x, w10.y, w10.z, w10.w, w11.x, w11.y, w11.z, w11.w};
      const Mem qm0 = {wq0}, qm1 = {wq1};
#pragma unroll
      for (u32 t = 0; t < TMAX; t++) {
        if (t >= T) break;
        const G u8 *xt = xq + (unsigned long)t * xs;
        const G u32 *aw = (const G u32 *)xt;
        const G float *da = (const G float *)(xt + 32u * nb);
        if (ok0) {
          const u32x4 a0 = *(const G u32x4 *)(aw + bb0 * 8u);
          const u32x4 a1 = *(const G u32x4 *)(aw + bb0 * 8u + 4u);
          const u32 av[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
          const Mem am = {av};
          const int dot = (int)ie_q8q8_block(qm0, 0u, am, 0u);
          acc[t] = acc[t] + (sw0 * da[bb0]) * (float)dot;
        }
        if (ok1) {
          const u32x4 a0 = *(const G u32x4 *)(aw + bb1 * 8u);
          const u32x4 a1 = *(const G u32x4 *)(aw + bb1 * 8u + 4u);
          const u32 av[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
          const Mem am = {av};
          const int dot = (int)ie_q8q8_block(qm1, 0u, am, 0u);
          acc[t] = acc[t] + (sw1 * da[bb1]) * (float)dot;
        }
      }
    }
#pragma unroll
    for (u32 t = 0; t < TMAX; t++) {
      if (t >= T) break;
      const float v = wave_tree_f(acc[t]);
      if (l == 0u) y[(unsigned long)t * ys + r] = epilogue(v, r, bias, res ? res + (unsigned long)t * rs : 0);
    }
  }
}

KERNEL ie_gemv_q8q8_xt8(const G u32 *qw, const G f16 *qs, const G u8 *xq, G float *y, u32 rows, u32 nb,
                        const G float *bias, const G float *res, u32 T, u32 xs, u32 ys, u32 rs) {
  gemv_q8_xt_body(qw, qs, xq, y, rows, nb, bias, res, T, xs, ys, rs, 8u);
}


/* decode-mk: LDS-staged bank-free 2-row-pipelined Q8 GEMV for T=2..8 verify & draft.
 * Zero branches around GX_WLD loads or LDS reads; split into nb <= 64 (0 barriers in row loop)
 * and nb > 64 (chunked 64-block LDS + 2-stage b0 prefetch). 0-ULP bitwise identical to xt8. */
static LDS u32x4 xt8_a0[8][64]; /* 8,192 B: [t][b], 0 bank conflicts on ds_load_b128 */
static LDS u32x4 xt8_a1[8][64]; /* 8,192 B: [t][b] */
static LDS float xt8_da[8][64]; /* 2,048 B: [t][b] -> 18,432 B total (3 WGs/WGP) */

KERNEL ie_gemv_q8q8_xt8_64(const G u32 *qw, const G f16 *qs, const G u8 *xq, G float *y, u32 rows, u32 nb,
                           const G float *bias, const G float *res, u32 T, u32 xs, u32 ys, u32 rs) {
#pragma clang fp contract(off)
  const u32 wv = tid() >> 5, l = lane(), wstep = ngroups_x() * 8u;
  if (wv < T) {
    const G u8 *xt = xq + (unsigned long)wv * xs;
    const G u32 *aw = (const G u32 *)xt;
    const G float *da = (const G float *)(xt + 32u * nb);
    if (l < nb) {
      xt8_a0[wv][l] = *(const G u32x4 *)(aw + l * 8u);
      xt8_a1[wv][l] = *(const G u32x4 *)(aw + l * 8u + 4u);
      xt8_da[wv][l] = da[l];
    }
    if (l + 32u < nb) {
      xt8_a0[wv][l + 32u] = *(const G u32x4 *)(aw + (l + 32u) * 8u);
      xt8_a1[wv][l + 32u] = *(const G u32x4 *)(aw + (l + 32u) * 8u + 4u);
      xt8_da[wv][l + 32u] = da[l + 32u];
    }
  }
  lbarrier();
  const u32 r0 = (u32)__builtin_amdgcn_readfirstlane((int)(wgid() * 8u + wv));
  if (r0 >= rows) return;
  const int ok0 = l < nb, ok1 = l + 32u < nb;
  const u32 bb0 = ok0 ? l : 0u, bb1 = ok1 ? l + 32u : 0u;
  const unsigned long rstr_w = (unsigned long)wstep * (unsigned long)nb * 8ul;
  const unsigned long rstr_s = (unsigned long)wstep * (unsigned long)nb;
  const G u32 *wp0 = qw + (unsigned long)r0 * (unsigned long)nb * 8ul + (unsigned long)bb0 * 8ul;
  const G u32 *wp1 = qw + (unsigned long)r0 * (unsigned long)nb * 8ul + (unsigned long)bb1 * 8ul;
  const G f16 *sp0 = qs + (unsigned long)r0 * (unsigned long)nb + bb0;
  const G f16 *sp1 = qs + (unsigned long)r0 * (unsigned long)nb + bb1;
  /* Branchless back-to-back GX_WLD burst (safe: bb0, bb1 < nb and r0 < rows) */
  u32x4 w00 = GX_WLD(wp0), w01 = GX_WLD(wp0 + 4u);
  u32x4 w10 = GX_WLD(wp1), w11 = GX_WLD(wp1 + 4u);
  f16 s0h = *sp0, s1h = *sp1;
  for (u32 r = r0; r < rows; r += wstep) {
    const u32 rn = r + wstep;
    u32x4 nw00 = (u32x4)(0u), nw01 = (u32x4)(0u), nw10 = (u32x4)(0u), nw11 = (u32x4)(0u);
    f16 ns0h = (f16)0.0f, ns1h = (f16)0.0f;
    if (rn < rows) {
      wp0 += rstr_w; wp1 += rstr_w; sp0 += rstr_s; sp1 += rstr_s;
      nw00 = GX_WLD(wp0); nw01 = GX_WLD(wp0 + 4u); ns0h = *sp0;
      nw10 = GX_WLD(wp1); nw11 = GX_WLD(wp1 + 4u); ns1h = *sp1;
    }
    const float sw0 = (float)s0h, sw1 = (float)s1h;
    float acc[8];
#pragma unroll
    for (u32 t = 0u; t < 8u; t++) {
      if (t >= T) break;
      const u32x4 a0 = xt8_a0[t][bb0], a1 = xt8_a1[t][bb0];
      const u32x4 b0 = xt8_a0[t][bb1], b1 = xt8_a1[t][bb1];
      u32 d0 = ie_dot4_ss(0u, w00.x, a0.x);
      d0 = ie_dot4_ss(d0, w00.y, a0.y);
      d0 = ie_dot4_ss(d0, w00.z, a0.z);
      d0 = ie_dot4_ss(d0, w00.w, a0.w);
      d0 = ie_dot4_ss(d0, w01.x, a1.x);
      d0 = ie_dot4_ss(d0, w01.y, a1.y);
      d0 = ie_dot4_ss(d0, w01.z, a1.z);
      d0 = ie_dot4_ss(d0, w01.w, a1.w);
      float v = ok0 ? (0.0f + (sw0 * xt8_da[t][bb0]) * (float)(int)d0) : 0.0f;
      u32 d1 = ie_dot4_ss(0u, w10.x, b0.x);
      d1 = ie_dot4_ss(d1, w10.y, b0.y);
      d1 = ie_dot4_ss(d1, w10.z, b0.z);
      d1 = ie_dot4_ss(d1, w10.w, b0.w);
      d1 = ie_dot4_ss(d1, w11.x, b1.x);
      d1 = ie_dot4_ss(d1, w11.y, b1.y);
      d1 = ie_dot4_ss(d1, w11.z, b1.z);
      d1 = ie_dot4_ss(d1, w11.w, b1.w);
      acc[t] = ok1 ? (v + (sw1 * xt8_da[t][bb1]) * (float)(int)d1) : v;
      if (t & 1u) __builtin_amdgcn_sched_barrier(0);
    }
    const float bv = bias ? bias[r] : 0.0f;
#pragma unroll
    for (u32 t = 0u; t < 8u; t++) {
      if (t >= T) break;
      const float vt = wave_tree_f(acc[t]);
      if (l == 0u) {
        float v = bias ? vt + bv : vt;
        if (res) v += res[(unsigned long)t * rs + r];
        y[(unsigned long)t * ys + r] = v;
      }
    }
    w00 = nw00; w01 = nw01; w10 = nw10; w11 = nw11; s0h = ns0h; s1h = ns1h;
  }
}

/* Large-K path (nb > 64: wo nb=128, wdown nb=192, hc_adown/fdown nb=256). */
KERNEL ie_gemv_q8q8_xt8_k(const G u32 *qw, const G f16 *qs, const G u8 *xq, G float *y, u32 rows, u32 nb,
                          const G float *bias, const G float *res, u32 T, u32 xs, u32 ys, u32 rs) {
#pragma clang fp contract(off)
  const u32 wv = tid() >> 5, l = lane(), wstep = ngroups_x() * 8u;
  for (u32 rbase = wgid() * 8u; rbase < rows; rbase += wstep) {
    const u32 r = (u32)__builtin_amdgcn_readfirstlane((int)(rbase + wv));
    const int has_r = r < rows;
    float acc[8];
#pragma unroll
    for (u32 t = 0u; t < 8u; t++) acc[t] = 0.0f;
    const G u32 *row_w = qw + (unsigned long)(has_r ? r : 0u) * (unsigned long)nb * 8ul;
    const G f16 *row_s = qs + (unsigned long)(has_r ? r : 0u) * (unsigned long)nb;
    u32x4 w00 = (u32x4)(0u), w01 = (u32x4)(0u), w10 = (u32x4)(0u), w11 = (u32x4)(0u);
    f16 s0h = (f16)0.0f, s1h = (f16)0.0f;
    if (has_r) {
      w00 = GX_WLD(row_w + l * 8u); w01 = GX_WLD(row_w + l * 8u + 4u); s0h = row_s[l];
      w10 = GX_WLD(row_w + (l + 32u) * 8u); w11 = GX_WLD(row_w + (l + 32u) * 8u + 4u); s1h = row_s[l + 32u];
    }
    for (u32 b0 = 0u; b0 < nb; b0 += 64u) {
      if (b0 > 0u) lbarrier();
      if (wv < T) {
        const G u8 *xt = xq + (unsigned long)wv * xs;
        const G u32 *aw = (const G u32 *)xt;
        const G float *da = (const G float *)(xt + 32u * nb);
        const u32 i0 = b0 + l, i1 = b0 + 32u + l;
        if (i0 < nb) {
          xt8_a0[wv][l] = *(const G u32x4 *)(aw + i0 * 8u);
          xt8_a1[wv][l] = *(const G u32x4 *)(aw + i0 * 8u + 4u);
          xt8_da[wv][l] = da[i0];
        }
        if (i1 < nb) {
          xt8_a0[wv][l + 32u] = *(const G u32x4 *)(aw + i1 * 8u);
          xt8_a1[wv][l + 32u] = *(const G u32x4 *)(aw + i1 * 8u + 4u);
          xt8_da[wv][l + 32u] = da[i1];
        }
      }
      lbarrier();
      if (has_r) {
        const int ok0 = b0 + l < nb, ok1 = b0 + 32u + l < nb;
        const u32 nb0 = b0 + 64u;
        u32x4 nw00 = (u32x4)(0u), nw01 = (u32x4)(0u), nw10 = (u32x4)(0u), nw11 = (u32x4)(0u);
        f16 ns0h = (f16)0.0f, ns1h = (f16)0.0f;
        if (nb0 < nb) {
          const u32 nb_0 = nb0 + l < nb ? nb0 + l : 0u;
          const u32 nb_1 = nb0 + 32u + l < nb ? nb0 + 32u + l : 0u;
          nw00 = GX_WLD(row_w + nb_0 * 8u); nw01 = GX_WLD(row_w + nb_0 * 8u + 4u); ns0h = row_s[nb_0];
          nw10 = GX_WLD(row_w + nb_1 * 8u); nw11 = GX_WLD(row_w + nb_1 * 8u + 4u); ns1h = row_s[nb_1];
        }
        const float sw0 = (float)s0h, sw1 = (float)s1h;
#pragma unroll
        for (u32 t = 0u; t < 8u; t++) {
          if (t >= T) break;
          const u32x4 a0 = xt8_a0[t][l], a1 = xt8_a1[t][l];
          const u32x4 b0v = xt8_a0[t][l + 32u], b1v = xt8_a1[t][l + 32u];
          u32 d0 = ie_dot4_ss(0u, w00.x, a0.x);
          d0 = ie_dot4_ss(d0, w00.y, a0.y);
          d0 = ie_dot4_ss(d0, w00.z, a0.z);
          d0 = ie_dot4_ss(d0, w00.w, a0.w);
          d0 = ie_dot4_ss(d0, w01.x, a1.x);
          d0 = ie_dot4_ss(d0, w01.y, a1.y);
          d0 = ie_dot4_ss(d0, w01.z, a1.z);
          d0 = ie_dot4_ss(d0, w01.w, a1.w);
          float at = ok0 ? (acc[t] + (sw0 * xt8_da[t][l]) * (float)(int)d0) : acc[t];
          u32 d1 = ie_dot4_ss(0u, w10.x, b0v.x);
          d1 = ie_dot4_ss(d1, w10.y, b0v.y);
          d1 = ie_dot4_ss(d1, w10.z, b0v.z);
          d1 = ie_dot4_ss(d1, w10.w, b0v.w);
          d1 = ie_dot4_ss(d1, w11.x, b1v.x);
          d1 = ie_dot4_ss(d1, w11.y, b1v.y);
          d1 = ie_dot4_ss(d1, w11.z, b1v.z);
          d1 = ie_dot4_ss(d1, w11.w, b1v.w);
          acc[t] = ok1 ? (at + (sw1 * xt8_da[t][l + 32u]) * (float)(int)d1) : at;
          if (t & 1u) __builtin_amdgcn_sched_barrier(0);
        }
        w00 = nw00; w01 = nw01; w10 = nw10; w11 = nw11; s0h = ns0h; s1h = ns1h;
      }
    }
    if (has_r) {
      const float bv = bias ? bias[r] : 0.0f;
#pragma unroll
      for (u32 t = 0u; t < 8u; t++) {
        if (t >= T) break;
        const float vt = wave_tree_f(acc[t]);
        if (l == 0u) {
          float v = bias ? vt + bv : vt;
          if (res) v += res[(unsigned long)t * rs + r];
          y[(unsigned long)t * ys + r] = v;
        }
      }
    }
    if (rbase + wstep < rows) lbarrier();
  }
}


/* decode-mk: 2-row/wave 8x-GX_WLD high-MLP Q8 GEMV for nb <= 64, T=2..8 (ie_gemv_q8q8_xt8_64r2).
 * Doubles GX_WLD MLP (4 -> 8 loads in flight) and halves LDS bandwidth vs ie_gemv_q8q8_xt8_64.
 * 0-ULP BITWISE EXACT vs ie_gemv_q8q8_xt8! */
KERNEL ie_gemv_q8q8_xt8_64r2(const G u32 *qw, const G f16 *qs, const G u8 *xq, G float *y, u32 rows, u32 nb,
                             const G float *bias, const G float *res, u32 T, u32 xs, u32 ys, u32 rs) {
#pragma clang fp contract(off)
  const u32 wv = tid() >> 5, l = lane(), wstep = ngroups_x() * 16u;
  if (wv < T) {
    const G u8 *xt = xq + (unsigned long)wv * xs;
    const G u32 *aw = (const G u32 *)xt;
    const G float *da = (const G float *)(xt + 32u * nb);
    if (l < nb) {
      xt8_a0[wv][l] = *(const G u32x4 *)(aw + l * 8u);
      xt8_a1[wv][l] = *(const G u32x4 *)(aw + l * 8u + 4u);
      xt8_da[wv][l] = da[l];
    }
    if (l + 32u < nb) {
      xt8_a0[wv][l + 32u] = *(const G u32x4 *)(aw + (l + 32u) * 8u);
      xt8_a1[wv][l + 32u] = *(const G u32x4 *)(aw + (l + 32u) * 8u + 4u);
      xt8_da[wv][l + 32u] = da[l + 32u];
    }
  }
  lbarrier();
  const u32 r_init = (u32)__builtin_amdgcn_readfirstlane((int)((wgid() * 8u + wv) * 2u));
  if (r_init >= rows) return;
  const int ok0 = l < nb, ok1 = l + 32u < nb;
  const u32 bb0 = ok0 ? l : 0u, bb1 = ok1 ? l + 32u : 0u;
  const unsigned long nb8 = (unsigned long)nb * 8ul;
  for (u32 r0 = r_init; r0 < rows; r0 += wstep) {
    const u32 r1 = r0 + 1u;
    const int has1 = r1 < rows;
    const u32 rr1 = has1 ? r1 : r0;
    const G u32 *wp0a = qw + (unsigned long)r0 * nb8 + (unsigned long)bb0 * 8ul;
    const G u32 *wp1a = qw + (unsigned long)r0 * nb8 + (unsigned long)bb1 * 8ul;
    const G u32 *wp0b = qw + (unsigned long)rr1 * nb8 + (unsigned long)bb0 * 8ul;
    const G u32 *wp1b = qw + (unsigned long)rr1 * nb8 + (unsigned long)bb1 * 8ul;
    /* 8 x GX_WLD back-to-back burst (4 KB/wave in flight, matching ie_gemv_q8q8_x 237 GB/s!) */
    const u32x4 w00a = GX_WLD(wp0a), w01a = GX_WLD(wp0a + 4u);
    const u32x4 w10a = GX_WLD(wp1a), w11a = GX_WLD(wp1a + 4u);
    const u32x4 w00b = GX_WLD(wp0b), w01b = GX_WLD(wp0b + 4u);
    const u32x4 w10b = GX_WLD(wp1b), w11b = GX_WLD(wp1b + 4u);
    const f16 s0ha = qs[(unsigned long)r0 * nb + bb0], s1ha = qs[(unsigned long)r0 * nb + bb1];
    const f16 s0hb = qs[(unsigned long)rr1 * nb + bb0], s1hb = qs[(unsigned long)rr1 * nb + bb1];
    const float sw0a = (float)s0ha, sw1a = (float)s1ha, sw0b = (float)s0hb, sw1b = (float)s1hb;
    float acc0[8], acc1[8];
#pragma unroll
    for (u32 t = 0u; t < 8u; t++) {
      if (t >= T) break;
      const u32x4 a0 = xt8_a0[t][bb0], a1 = xt8_a1[t][bb0];
      const u32x4 b0 = xt8_a0[t][bb1], b1 = xt8_a1[t][bb1];
      const float d_0 = xt8_da[t][bb0], d_1 = xt8_da[t][bb1];
      u32 d0a = ie_dot4_ss(0u, w00a.x, a0.x), d0b = ie_dot4_ss(0u, w00b.x, a0.x);
      d0a = ie_dot4_ss(d0a, w00a.y, a0.y); d0b = ie_dot4_ss(d0b, w00b.y, a0.y);
      d0a = ie_dot4_ss(d0a, w00a.z, a0.z); d0b = ie_dot4_ss(d0b, w00b.z, a0.z);
      d0a = ie_dot4_ss(d0a, w00a.w, a0.w); d0b = ie_dot4_ss(d0b, w00b.w, a0.w);
      d0a = ie_dot4_ss(d0a, w01a.x, a1.x); d0b = ie_dot4_ss(d0b, w01b.x, a1.x);
      d0a = ie_dot4_ss(d0a, w01a.y, a1.y); d0b = ie_dot4_ss(d0b, w01b.y, a1.y);
      d0a = ie_dot4_ss(d0a, w01a.z, a1.z); d0b = ie_dot4_ss(d0b, w01b.z, a1.z);
      d0a = ie_dot4_ss(d0a, w01a.w, a1.w); d0b = ie_dot4_ss(d0b, w01b.w, a1.w);
      float va = ok0 ? (0.0f + (sw0a * d_0) * (float)(int)d0a) : 0.0f;
      float vb = ok0 ? (0.0f + (sw0b * d_0) * (float)(int)d0b) : 0.0f;
      u32 d1a = ie_dot4_ss(0u, w10a.x, b0.x), d1b = ie_dot4_ss(0u, w10b.x, b0.x);
      d1a = ie_dot4_ss(d1a, w10a.y, b0.y); d1b = ie_dot4_ss(d1b, w10b.y, b0.y);
      d1a = ie_dot4_ss(d1a, w10a.z, b0.z); d1b = ie_dot4_ss(d1b, w10b.z, b0.z);
      d1a = ie_dot4_ss(d1a, w10a.w, b0.w); d1b = ie_dot4_ss(d1b, w10b.w, b0.w);
      d1a = ie_dot4_ss(d1a, w11a.x, b1.x); d1b = ie_dot4_ss(d1b, w11b.x, b1.x);
      d1a = ie_dot4_ss(d1a, w11a.y, b1.y); d1b = ie_dot4_ss(d1b, w11b.y, b1.y);
      d1a = ie_dot4_ss(d1a, w11a.z, b1.z); d1b = ie_dot4_ss(d1b, w11b.z, b1.z);
      d1a = ie_dot4_ss(d1a, w11a.w, b1.w); d1b = ie_dot4_ss(d1b, w11b.w, b1.w);
      acc0[t] = ok1 ? (va + (sw1a * d_1) * (float)(int)d1a) : va;
      acc1[t] = ok1 ? (vb + (sw1b * d_1) * (float)(int)d1b) : vb;
      if (t & 1u) __builtin_amdgcn_sched_barrier(0);
    }
    const float bv0 = bias ? bias[r0] : 0.0f;
    const float bv1 = (bias && has1) ? bias[r1] : 0.0f;
#pragma unroll
    for (u32 t = 0u; t < 8u; t++) {
      if (t >= T) break;
      const float vt0 = wave_tree_f(acc0[t]);
      const float vt1 = wave_tree_f(acc1[t]);
      if (l == 0u) {
        float v0 = bias ? vt0 + bv0 : vt0;
        if (res) v0 += res[(unsigned long)t * rs + r0];
        y[(unsigned long)t * ys + r0] = v0;
        if (has1) {
          float v1 = bias ? vt1 + bv1 : vt1;
          if (res) v1 += res[(unsigned long)t * rs + r1];
          y[(unsigned long)t * ys + r1] = v1;
        }
      }
    }
  }
}

/* decode-mk: Zero-barrier 8x-GX_WLD Q8 GEMV for 64 < nb <= 128 (wo 2048x4096 = 52% of xt8_k!).
 * Stages ALL 128 blocks x T <= 8 tokens into 36,864 B LDS ONCE before for (r) -> ZERO lbarrier()s
 * in the row loop, ZERO b0 loop, ALL 8 x GX_WLD issued back-to-back, 0 inner execz! 0-ULP BITWISE EXACT! */
static LDS u32x4 xt8_128_a0[8][128]; /* 16,384 B */
static LDS u32x4 xt8_128_a1[8][128]; /* 16,384 B */
static LDS float xt8_128_da[8][128]; /*  4,096 B -> 36,864 B total (1 WG/WGP = 20 WGs) */

KERNEL ie_gemv_q8q8_xt8_128(const G u32 *qw, const G f16 *qs, const G u8 *xq, G float *y, u32 rows, u32 nb,
                            const G float *bias, const G float *res, u32 T, u32 xs, u32 ys, u32 rs) {
#pragma clang fp contract(off)
  const u32 wv = tid() >> 5, l = lane(), wstep = ngroups_x() * 8u;
  if (wv < T) {
    const G u8 *xt = xq + (unsigned long)wv * xs;
    const G u32 *aw = (const G u32 *)xt;
    const G float *da = (const G float *)(xt + 32u * nb);
#pragma unroll
    for (u32 k = 0u; k < 4u; k++) {
      const u32 b = k * 32u + l;
      if (b < nb) {
        xt8_128_a0[wv][b] = *(const G u32x4 *)(aw + b * 8u);
        xt8_128_a1[wv][b] = *(const G u32x4 *)(aw + b * 8u + 4u);
        xt8_128_da[wv][b] = da[b];
      }
    }
  }
  lbarrier();
  const u32 r0 = (u32)__builtin_amdgcn_readfirstlane((int)(wgid() * 8u + wv));
  if (r0 >= rows) return;
  const int ok0 = l < nb, ok1 = l + 32u < nb, ok2 = l + 64u < nb, ok3 = l + 96u < nb;
  const u32 bb0 = ok0 ? l : 0u, bb1 = ok1 ? l + 32u : 0u, bb2 = ok2 ? l + 64u : 0u, bb3 = ok3 ? l + 96u : 0u;
  const unsigned long nb8 = (unsigned long)nb * 8ul;
  for (u32 r = r0; r < rows; r += wstep) {
    const G u32 *rw = qw + (unsigned long)r * nb8;
    const G f16 *rs_p = qs + (unsigned long)r * nb;
    /* ALL 8 x GX_WLD (b = l, l+32, l+64, l+96 = 4 KB/wave) back-to-back FIRST, then 4 f16 scales! */
    const u32x4 w00 = GX_WLD(rw + bb0 * 8u), w01 = GX_WLD(rw + bb0 * 8u + 4u);
    const u32x4 w10 = GX_WLD(rw + bb1 * 8u), w11 = GX_WLD(rw + bb1 * 8u + 4u);
    const u32x4 w20 = GX_WLD(rw + bb2 * 8u), w21 = GX_WLD(rw + bb2 * 8u + 4u);
    const u32x4 w30 = GX_WLD(rw + bb3 * 8u), w31 = GX_WLD(rw + bb3 * 8u + 4u);
    const f16 s0h = rs_p[bb0], s1h = rs_p[bb1], s2h = rs_p[bb2], s3h = rs_p[bb3];
    const float sw0 = (float)s0h, sw1 = (float)s1h, sw2 = (float)s2h, sw3 = (float)s3h;
    float acc[8];
#pragma unroll
    for (u32 t = 0u; t < 8u; t++) {
      if (t >= T) break;
      float v = 0.0f;
      {
        const u32x4 a0 = xt8_128_a0[t][bb0], a1 = xt8_128_a1[t][bb0];
        const float d_ = xt8_128_da[t][bb0];
        u32 d = ie_dot4_ss(0u, w00.x, a0.x);
        d = ie_dot4_ss(d, w00.y, a0.y); d = ie_dot4_ss(d, w00.z, a0.z); d = ie_dot4_ss(d, w00.w, a0.w);
        d = ie_dot4_ss(d, w01.x, a1.x); d = ie_dot4_ss(d, w01.y, a1.y); d = ie_dot4_ss(d, w01.z, a1.z);
        d = ie_dot4_ss(d, w01.w, a1.w);
        v = ok0 ? (v + (sw0 * d_) * (float)(int)d) : v;
      }
      {
        const u32x4 a0 = xt8_128_a0[t][bb1], a1 = xt8_128_a1[t][bb1];
        const float d_ = xt8_128_da[t][bb1];
        u32 d = ie_dot4_ss(0u, w10.x, a0.x);
        d = ie_dot4_ss(d, w10.y, a0.y); d = ie_dot4_ss(d, w10.z, a0.z); d = ie_dot4_ss(d, w10.w, a0.w);
        d = ie_dot4_ss(d, w11.x, a1.x); d = ie_dot4_ss(d, w11.y, a1.y); d = ie_dot4_ss(d, w11.z, a1.z);
        d = ie_dot4_ss(d, w11.w, a1.w);
        v = ok1 ? (v + (sw1 * d_) * (float)(int)d) : v;
      }
      {
        const u32x4 a0 = xt8_128_a0[t][bb2], a1 = xt8_128_a1[t][bb2];
        const float d_ = xt8_128_da[t][bb2];
        u32 d = ie_dot4_ss(0u, w20.x, a0.x);
        d = ie_dot4_ss(d, w20.y, a0.y); d = ie_dot4_ss(d, w20.z, a0.z); d = ie_dot4_ss(d, w20.w, a0.w);
        d = ie_dot4_ss(d, w21.x, a1.x); d = ie_dot4_ss(d, w21.y, a1.y); d = ie_dot4_ss(d, w21.z, a1.z);
        d = ie_dot4_ss(d, w21.w, a1.w);
        v = ok2 ? (v + (sw2 * d_) * (float)(int)d) : v;
      }
      {
        const u32x4 a0 = xt8_128_a0[t][bb3], a1 = xt8_128_a1[t][bb3];
        const float d_ = xt8_128_da[t][bb3];
        u32 d = ie_dot4_ss(0u, w30.x, a0.x);
        d = ie_dot4_ss(d, w30.y, a0.y); d = ie_dot4_ss(d, w30.z, a0.z); d = ie_dot4_ss(d, w30.w, a0.w);
        d = ie_dot4_ss(d, w31.x, a1.x); d = ie_dot4_ss(d, w31.y, a1.y); d = ie_dot4_ss(d, w31.z, a1.z);
        d = ie_dot4_ss(d, w31.w, a1.w);
        v = ok3 ? (v + (sw3 * d_) * (float)(int)d) : v;
      }
      acc[t] = v;
      if (t & 1u) __builtin_amdgcn_sched_barrier(0);
    }
    const float bv = bias ? bias[r] : 0.0f;
#pragma unroll
    for (u32 t = 0u; t < 8u; t++) {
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

/* decode-mk: 2-row/wave double-buffered 64-block LDS 8x-GX_WLD Q8 GEMV for nb > 128 (hc_adown/fdown rows=260 nb=256,
 * df_block wdown nb=192). 16 rows/WG -> rows=260 finishes in 17 WGs = ONE SINGLE PASS at 1 WG/WGP!
 * Reuses xt8_128_* as [2][8][64] double buffer -> ONLY 1 lbarrier() per 64 blocks! 0-ULP BITWISE EXACT! */
KERNEL ie_gemv_q8q8_xt8_k2(const G u32 *qw, const G f16 *qs, const G u8 *xq, G float *y, u32 rows, u32 nb,
                           const G float *bias, const G float *res, u32 T, u32 xs, u32 ys, u32 rs) {
#pragma clang fp contract(off)
  const u32 wv = tid() >> 5, l = lane(), wstep = ngroups_x() * 16u;
  const unsigned long nb8 = (unsigned long)nb * 8ul;
  u32 buf = 0u;
  for (u32 rbase = wgid() * 16u; rbase < rows; rbase += wstep) {
    const u32 r0 = (u32)__builtin_amdgcn_readfirstlane((int)(rbase + wv * 2u));
    const u32 r1 = r0 + 1u;
    const int has0 = r0 < rows, has1 = r1 < rows;
    const u32 rr0 = has0 ? r0 : 0u, rr1 = has1 ? r1 : rr0;
    const G u32 *rwa = qw + (unsigned long)rr0 * nb8, *rwb = qw + (unsigned long)rr1 * nb8;
    const G f16 *rsa = qs + (unsigned long)rr0 * nb, *rsb = qs + (unsigned long)rr1 * nb;
    float acc0[8], acc1[8];
#pragma unroll
    for (u32 t = 0u; t < 8u; t++) acc0[t] = 0.0f, acc1[t] = 0.0f;
    for (u32 b0 = 0u; b0 < nb; b0 += 64u) {
      const u32 boff = buf * 64u;
      /* Load 64 blocks of xq into ping-pong slot boff WHILE issuing 8 x GX_WLD unconditionally for BOTH rows! */
      if (wv < T) {
        const G u8 *xt = xq + (unsigned long)wv * xs;
        const G u32 *aw = (const G u32 *)xt;
        const G float *da = (const G float *)(xt + 32u * nb);
        const u32 i0 = b0 + l, i1 = b0 + 32u + l;
        if (i0 < nb) {
          xt8_128_a0[wv][boff + l] = *(const G u32x4 *)(aw + i0 * 8u);
          xt8_128_a1[wv][boff + l] = *(const G u32x4 *)(aw + i0 * 8u + 4u);
          xt8_128_da[wv][boff + l] = da[i0];
        }
        if (i1 < nb) {
          xt8_128_a0[wv][boff + l + 32u] = *(const G u32x4 *)(aw + i1 * 8u);
          xt8_128_a1[wv][boff + l + 32u] = *(const G u32x4 *)(aw + i1 * 8u + 4u);
          xt8_128_da[wv][boff + l + 32u] = da[i1];
        }
      }
      const int ok0 = b0 + l < nb, ok1 = b0 + 32u + l < nb;
      const u32 nb_0 = ok0 ? b0 + l : 0u, nb_1 = ok1 ? b0 + 32u + l : 0u;
      const u32x4 w00a = GX_WLD(rwa + nb_0 * 8u), w01a = GX_WLD(rwa + nb_0 * 8u + 4u);
      const u32x4 w10a = GX_WLD(rwa + nb_1 * 8u), w11a = GX_WLD(rwa + nb_1 * 8u + 4u);
      const u32x4 w00b = GX_WLD(rwb + nb_0 * 8u), w01b = GX_WLD(rwb + nb_0 * 8u + 4u);
      const u32x4 w10b = GX_WLD(rwb + nb_1 * 8u), w11b = GX_WLD(rwb + nb_1 * 8u + 4u);
      const f16 s0ha = rsa[nb_0], s1ha = rsa[nb_1], s0hb = rsb[nb_0], s1hb = rsb[nb_1];
      lbarrier(); /* ONLY 1 lbarrier() per 64 blocks! Overlaps 8 x GX_WLD with LDS staging! */
      const float m0a = ok0 ? (float)s0ha : 0.0f, m1a = ok1 ? (float)s1ha : 0.0f;
      const float m0b = ok0 ? (float)s0hb : 0.0f, m1b = ok1 ? (float)s1hb : 0.0f;
#pragma unroll
      for (u32 t = 0u; t < 8u; t++) {
        const u32x4 a0 = xt8_128_a0[t][boff + l], a1 = xt8_128_a1[t][boff + l];
        const u32x4 b0v = xt8_128_a0[t][boff + l + 32u], b1v = xt8_128_a1[t][boff + l + 32u];
        const float d_0 = xt8_128_da[t][boff + l], d_1 = xt8_128_da[t][boff + l + 32u];
        u32 d0a = ie_dot4_ss(0u, w00a.x, a0.x), d0b = ie_dot4_ss(0u, w00b.x, a0.x);
        d0a = ie_dot4_ss(d0a, w00a.y, a0.y); d0b = ie_dot4_ss(d0b, w00b.y, a0.y);
        d0a = ie_dot4_ss(d0a, w00a.z, a0.z); d0b = ie_dot4_ss(d0b, w00b.z, a0.z);
        d0a = ie_dot4_ss(d0a, w00a.w, a0.w); d0b = ie_dot4_ss(d0b, w00b.w, a0.w);
        d0a = ie_dot4_ss(d0a, w01a.x, a1.x); d0b = ie_dot4_ss(d0b, w01b.x, a1.x);
        d0a = ie_dot4_ss(d0a, w01a.y, a1.y); d0b = ie_dot4_ss(d0b, w01b.y, a1.y);
        d0a = ie_dot4_ss(d0a, w01a.z, a1.z); d0b = ie_dot4_ss(d0b, w01b.z, a1.z);
        d0a = ie_dot4_ss(d0a, w01a.w, a1.w); d0b = ie_dot4_ss(d0b, w01b.w, a1.w);
        float va = acc0[t] + (m0a * d_0) * (float)(int)d0a;
        float vb = acc1[t] + (m0b * d_0) * (float)(int)d0b;
        u32 d1a = ie_dot4_ss(0u, w10a.x, b0v.x), d1b = ie_dot4_ss(0u, w10b.x, b0v.x);
        d1a = ie_dot4_ss(d1a, w10a.y, b0v.y); d1b = ie_dot4_ss(d1b, w10b.y, b0v.y);
        d1a = ie_dot4_ss(d1a, w10a.z, b0v.z); d1b = ie_dot4_ss(d1b, w10b.z, b0v.z);
        d1a = ie_dot4_ss(d1a, w10a.w, b0v.w); d1b = ie_dot4_ss(d1b, w10b.w, b0v.w);
        d1a = ie_dot4_ss(d1a, w11a.x, b1v.x); d1b = ie_dot4_ss(d1b, w11b.x, b1v.x);
        d1a = ie_dot4_ss(d1a, w11a.y, b1v.y); d1b = ie_dot4_ss(d1b, w11b.y, b1v.y);
        d1a = ie_dot4_ss(d1a, w11a.z, b1v.z); d1b = ie_dot4_ss(d1b, w11b.z, b1v.z);
        d1a = ie_dot4_ss(d1a, w11a.w, b1v.w); d1b = ie_dot4_ss(d1b, w11b.w, b1v.w);
        acc0[t] = va + (m1a * d_1) * (float)(int)d1a;
        acc1[t] = vb + (m1b * d_1) * (float)(int)d1b;
        __builtin_amdgcn_sched_barrier(0);
      }
      buf ^= 1u;
    }
    if (has0) {
      const float bv0 = bias ? bias[r0] : 0.0f;
      const float bv1 = (bias && has1) ? bias[r1] : 0.0f;
#pragma unroll
      for (u32 t = 0u; t < 8u; t++) {
        if (t >= T) break;
        const float vt0 = wave_tree_f(acc0[t]);
        const float vt1 = wave_tree_f(acc1[t]);
        if (l == 0u) {
          float v0 = bias ? vt0 + bv0 : vt0;
          if (res) v0 += res[(unsigned long)t * rs + r0];
          y[(unsigned long)t * ys + r0] = v0;
          if (has1) {
            float v1 = bias ? vt1 + bv1 : vt1;
            if (res) v1 += res[(unsigned long)t * rs + r1];
            y[(unsigned long)t * ys + r1] = v1;
          }
        }
      }
    }
  }
}


/* decode-mk: T=9..16 high-MLP LDS-staged Q8 GEMV kernels (IE_GEMV_XT16=1, eliminates T=8->9 cliff!).
 * 36,864 B LDS (3 WGs/WGP = 60 concurrent WGs on gfx1151 -> full WG=40 occupancy, 0-ULP BITWISE EXACT). */
static LDS u32x4 xt16_a0[16][64]; /* 16,384 B */
static LDS u32x4 xt16_a1[16][64]; /* 16,384 B */
static LDS float xt16_da[16][64]; /*  4,096 B -> 36,864 B total */

KERNEL ie_gemv_q8q8_xt16_64r2(const G u32 *qw, const G f16 *qs, const G u8 *xq, G float *y, u32 rows, u32 nb,
                              const G float *bias, const G float *res, u32 T, u32 xs, u32 ys, u32 rs) {
#pragma clang fp contract(off)
  const u32 wv = tid() >> 5, l = lane(), wstep = ngroups_x() * 16u;
  for (u32 tok = wv; tok < T; tok += 8u) {
    const G u8 *xt = xq + (unsigned long)tok * xs;
    const G u32 *aw = (const G u32 *)xt;
    const G float *da = (const G float *)(xt + 32u * nb);
    if (l < nb) {
      xt16_a0[tok][l] = *(const G u32x4 *)(aw + l * 8u);
      xt16_a1[tok][l] = *(const G u32x4 *)(aw + l * 8u + 4u);
      xt16_da[tok][l] = da[l];
    }
    if (l + 32u < nb) {
      xt16_a0[tok][l + 32u] = *(const G u32x4 *)(aw + (l + 32u) * 8u);
      xt16_a1[tok][l + 32u] = *(const G u32x4 *)(aw + (l + 32u) * 8u + 4u);
      xt16_da[tok][l + 32u] = da[l + 32u];
    }
  }
  lbarrier();
  const u32 r_init = (u32)__builtin_amdgcn_readfirstlane((int)((wgid() * 8u + wv) * 2u));
  if (r_init >= rows) return;
  const int ok0 = l < nb, ok1 = l + 32u < nb;
  const u32 bb0 = ok0 ? l : 0u, bb1 = ok1 ? l + 32u : 0u;
  const unsigned long nb8 = (unsigned long)nb * 8ul;
  for (u32 r0 = r_init; r0 < rows; r0 += wstep) {
    const u32 r1 = r0 + 1u;
    const int has1 = r1 < rows;
    const u32 rr1 = has1 ? r1 : r0;
    const G u32 *wp0a = qw + (unsigned long)r0 * nb8 + (unsigned long)bb0 * 8ul;
    const G u32 *wp1a = qw + (unsigned long)r0 * nb8 + (unsigned long)bb1 * 8ul;
    const G u32 *wp0b = qw + (unsigned long)rr1 * nb8 + (unsigned long)bb0 * 8ul;
    const G u32 *wp1b = qw + (unsigned long)rr1 * nb8 + (unsigned long)bb1 * 8ul;
    const u32x4 w00a = GX_WLD(wp0a), w01a = GX_WLD(wp0a + 4u);
    const u32x4 w10a = GX_WLD(wp1a), w11a = GX_WLD(wp1a + 4u);
    const u32x4 w00b = GX_WLD(wp0b), w01b = GX_WLD(wp0b + 4u);
    const u32x4 w10b = GX_WLD(wp1b), w11b = GX_WLD(wp1b + 4u);
    const f16 s0ha = qs[(unsigned long)r0 * nb + bb0], s1ha = qs[(unsigned long)r0 * nb + bb1];
    const f16 s0hb = qs[(unsigned long)rr1 * nb + bb0], s1hb = qs[(unsigned long)rr1 * nb + bb1];
    const float sw0a = (float)s0ha, sw1a = (float)s1ha, sw0b = (float)s0hb, sw1b = (float)s1hb;
    const float bv0 = bias ? bias[r0] : 0.0f;
    const float bv1 = (bias && has1) ? bias[r1] : 0.0f;
#pragma clang loop unroll(disable)
    for (u32 t = 0u; t < T; t++) {
      const u32x4 a0 = xt16_a0[t][bb0], a1 = xt16_a1[t][bb0];
      const u32x4 b0 = xt16_a0[t][bb1], b1 = xt16_a1[t][bb1];
      const float d_0 = xt16_da[t][bb0], d_1 = xt16_da[t][bb1];
      u32 d0a = ie_dot4_ss(0u, w00a.x, a0.x), d0b = ie_dot4_ss(0u, w00b.x, a0.x);
      d0a = ie_dot4_ss(d0a, w00a.y, a0.y); d0b = ie_dot4_ss(d0b, w00b.y, a0.y);
      d0a = ie_dot4_ss(d0a, w00a.z, a0.z); d0b = ie_dot4_ss(d0b, w00b.z, a0.z);
      d0a = ie_dot4_ss(d0a, w00a.w, a0.w); d0b = ie_dot4_ss(d0b, w00b.w, a0.w);
      d0a = ie_dot4_ss(d0a, w01a.x, a1.x); d0b = ie_dot4_ss(d0b, w01b.x, a1.x);
      d0a = ie_dot4_ss(d0a, w01a.y, a1.y); d0b = ie_dot4_ss(d0b, w01b.y, a1.y);
      d0a = ie_dot4_ss(d0a, w01a.z, a1.z); d0b = ie_dot4_ss(d0b, w01b.z, a1.z);
      d0a = ie_dot4_ss(d0a, w01a.w, a1.w); d0b = ie_dot4_ss(d0b, w01b.w, a1.w);
      float va = ok0 ? (0.0f + (sw0a * d_0) * (float)(int)d0a) : 0.0f;
      float vb = ok0 ? (0.0f + (sw0b * d_0) * (float)(int)d0b) : 0.0f;
      u32 d1a = ie_dot4_ss(0u, w10a.x, b0.x), d1b = ie_dot4_ss(0u, w10b.x, b0.x);
      d1a = ie_dot4_ss(d1a, w10a.y, b0.y); d1b = ie_dot4_ss(d1b, w10b.y, b0.y);
      d1a = ie_dot4_ss(d1a, w10a.z, b0.z); d1b = ie_dot4_ss(d1b, w10b.z, b0.z);
      d1a = ie_dot4_ss(d1a, w10a.w, b0.w); d1b = ie_dot4_ss(d1b, w10b.w, b0.w);
      d1a = ie_dot4_ss(d1a, w11a.x, b1.x); d1b = ie_dot4_ss(d1b, w11b.x, b1.x);
      d1a = ie_dot4_ss(d1a, w11a.y, b1.y); d1b = ie_dot4_ss(d1b, w11b.y, b1.y);
      d1a = ie_dot4_ss(d1a, w11a.z, b1.z); d1b = ie_dot4_ss(d1b, w11b.z, b1.z);
      d1a = ie_dot4_ss(d1a, w11a.w, b1.w); d1b = ie_dot4_ss(d1b, w11b.w, b1.w);
      const float vt0 = wave_tree_f(ok1 ? (va + (sw1a * d_1) * (float)(int)d1a) : va);
      const float vt1 = wave_tree_f(ok1 ? (vb + (sw1b * d_1) * (float)(int)d1b) : vb);
      if (l == 0u) {
        float v0 = bias ? vt0 + bv0 : vt0;
        if (res) v0 += res[(unsigned long)t * rs + r0];
        y[(unsigned long)t * ys + r0] = v0;
        if (has1) {
          float v1 = bias ? vt1 + bv1 : vt1;
          if (res) v1 += res[(unsigned long)t * rs + r1];
          y[(unsigned long)t * ys + r1] = v1;
        }
      }
    }
  }
}

/* decode-mk: T=9..16 64-block-chunked 4x-GX_WLD Q8 GEMV for nb > 64 (wo 2048x4096 nb=128, df_wdown nb=192).
 * WG-uniform rbase loop (100% barrier-safe for any rows), 4x GX_WLD overlapped before xq LDS staging. */
KERNEL ie_gemv_q8q8_xt16_k64(const G u32 *qw, const G f16 *qs, const G u8 *xq, G float *y, u32 rows, u32 nb,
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
          xt16_a0[tok][l] = *(const G u32x4 *)(aw + i0 * 8u);
          xt16_a1[tok][l] = *(const G u32x4 *)(aw + i0 * 8u + 4u);
          xt16_da[tok][l] = da[i0];
        } else {
          xt16_da[tok][l] = 0.0f;
        }
        if (i1 < nb) {
          xt16_a0[tok][l + 32u] = *(const G u32x4 *)(aw + i1 * 8u);
          xt16_a1[tok][l + 32u] = *(const G u32x4 *)(aw + i1 * 8u + 4u);
          xt16_da[tok][l + 32u] = da[i1];
        } else {
          xt16_da[tok][l + 32u] = 0.0f;
        }
      }
      lbarrier();
      const float m0 = ok0 ? (float)s0h : 0.0f, m1 = ok1 ? (float)s1h : 0.0f;
#pragma unroll
      for (u32 t = 0u; t < 16u; t++) {
        const u32x4 a0 = xt16_a0[t][l], a1 = xt16_a1[t][l];
        const u32x4 b0v = xt16_a0[t][l + 32u], b1v = xt16_a1[t][l + 32u];
        const float d_0 = xt16_da[t][l], d_1 = xt16_da[t][l + 32u];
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
        __builtin_amdgcn_sched_barrier(0);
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

KERNEL ie_gemv_q8q8_xt16(const G u32 *qw, const G f16 *qs, const G u8 *xq, G float *y, u32 rows, u32 nb,
                         const G float *bias, const G float *res, u32 T, u32 xs, u32 ys, u32 rs) {
  gemv_q8_xt_body(qw, qs, xq, y, rows, nb, bias, res, T, xs, ys, rs, 16u);
}

/* Decode weight prefetch, on a second queue beside a one-token step (src/hip.c pf_step). The step's weight segments in
 * launch order: device address sp[j], start so[j] in their concatenation (so[ns]: the total), and sk[j] = the quants
 * address of the ie_gemv_q8q8_x launch that reads segment j, else 0. Each ie_gemv_q8q8_x publishes its quants address
 * in *cur as it starts; from then on these workgroups read the stream from the segment after it up to win bytes ahead,
 * 64 KB per claim (ctl[0]: the next byte to claim), so the GEMVs that follow find their weights in the 32 MB MALL
 * (about 3x DRAM's rate) while the small kernels between them leave DRAM idle. The loaded values are dropped. At the
 * step's last marked launch (segment lastk, the lm_head) the window moves to the next step's first weights, which the
 * lm_head's nontemporal reads and the host's round trip leave in the MALL; the kernel ends once it has claimed them, or
 * after about 20 ms without a new launch. Started on a cursor still at lastk, it serves a step from its start. */
#define PF_CH 65536u
static LDS unsigned long pf_go[2];
KERNEL ie_pf_run(const G unsigned long *sp, const G unsigned long *so, const G unsigned long *sk, u32 ns, u32 lastk,
                 const G unsigned long *cur, G unsigned long *ctl, unsigned long win) {
  const u32 t = tid();
  unsigned long seen = 0ul, base = 0ul, tl = 0ul;
  u32 j0 = 0u, started = 0u, wrap = 0u;
  if (t == 0u) {
    seen = __atomic_load_n(cur, __ATOMIC_RELAXED), tl = __builtin_readsteadycounter();
    if (seen == sk[lastk]) started = 1u; /* the last step ended: this step from its first weights (base 0) */
  }
  for (;;) {
    if (t == 0u) {
      unsigned long go = 0ul, len = 0ul;
      const unsigned long c = __atomic_load_n(cur, __ATOMIC_RELAXED), now = __builtin_readsteadycounter();
      int fin = 0;
      if (c != seen) {
        seen = c, tl = now;
        u32 j = j0;
        while (j < ns && sk[j] != c) j++;
        if (j == ns) /* the next step's launches */
          for (j = 0u; j < j0 && sk[j] != c; j++) {
          }
        if (j < ns && sk[j] == c) j0 = j, started = 1u, base = so[j + 1u];
        if (j == lastk) j0 = 0u, base = 0ul, wrap = 1u; /* the next step's first weights */
      }
      if (now - tl > 2000000ul) len = ~0ul;
      else if (started) {
        const unsigned long tot = so[ns], lim = base + win < tot ? base + win : tot;
        unsigned long p = __atomic_load_n(ctl, __ATOMIC_RELAXED);
        for (u32 tr = 0u; tr < 8u; tr++) {
          const unsigned long q = p < base || p > base + win ? base : p; /* behind the GEMVs, or the last step's */
          if (q >= lim) {
            fin = wrap; /* the next step's window claimed: its own launch takes over */
            break;
          }
          u32 lo = 0u, hi = ns; /* the segment of byte q: so[lo] <= q < so[lo + 1] */
          while (hi - lo > 1u) {
            const u32 mid = (lo + hi) >> 1;
            if (so[mid] <= q) lo = mid;
            else hi = mid;
          }
          unsigned long n = so[lo + 1u] - q;
          if (n > PF_CH) n = PF_CH;
          if (n > lim - q) n = lim - q;
          if (__atomic_compare_exchange_n(ctl, &p, q + n, 0, __ATOMIC_RELAXED, __ATOMIC_RELAXED)) {
            go = sp[lo] + (q - so[lo]), len = n;
            break;
          }
        }
      }
      if (fin) len = ~0ul;
      pf_go[0] = go, pf_go[1] = len;
      if (!len) __builtin_amdgcn_s_sleep(8);
    }
    lbarrier();
    const unsigned long go = pf_go[0] & ~15ul, len = pf_go[1];
    lbarrier();
    if (len == ~0ul) return;
    if (!len) continue;
    const G u32x4 *src = (const G u32x4 *)go;
    u32x4 v[PF_CH / 4096u];
#pragma unroll
    for (u32 i = 0; i < PF_CH / 4096u; i++)
      v[i] = (unsigned long)(i * NT + t) * 16u + 16u <= len ? src[i * NT + t] : (u32x4)(0u);
#pragma unroll
    for (u32 i = 0; i < PF_CH / 4096u; i++) __asm__ volatile("" ::"v"(v[i].x));
  }
}

/* The same GEMV for T <= 16 tokens (speculative decoding: verify several
 * tokens in one pass; prompt processing in chunks). Each weight block is loaded once and used for every
 * token. For each token the arithmetic and its order are those of
 * ie_gemv_q8q8, so token t's result is bitwise the result of a one-token
 * launch. xs: bytes between the Q8 activations of two tokens; ys: floats
 * between the outputs (and the residuals) of two tokens. */
#define GEMV_T 16u
KERNEL ie_gemv_q8q8_t(const G u32 *qw, const G f16 *qs, const G u8 *xq, G float *y, u32 rows, u32 nb,
                      const G float *bias, const G float *res, u32 T, u32 xs, u32 ys, u32 rs) {
  const u32 r = ie_gemv_row(wgid(), tid() >> 5), l = lane();
  if (r >= rows) return;
  float acc[GEMV_T];
  for (u32 j = 0; j < GEMV_T; j++) acc[j] = 0.0f;
  for (u32 t = 0; ie_lane_blk(l, t) < nb; t += GEMV_U) {
    u32x4 w0[GEMV_U], w1[GEMV_U];
    float sw[GEMV_U];
    int ok[GEMV_U];
    u32 bk[GEMV_U];
    for (u32 k = 0; k < GEMV_U; k++) {
      ok[k] = ie_lane_blk(l, t + k) < nb;
      const u32 b = ok[k] ? ie_lane_blk(l, t + k) : ie_lane_blk(l, t);
      bk[k] = b;
      const G u32 *wp = qw + ie_q8_dst_word(r, b, 0u, nb);
      w0[k] = *(const G u32x4 *)wp;
      w1[k] = *(const G u32x4 *)(wp + 4u);
      sw[k] = (float)qs[ie_q8_dst_scale(r, b, nb)];
    }
    for (u32 j = 0; j < GEMV_T; j++) {
      if (j >= T) break; /* uniform */
      const G u8 *xj = xq + j * xs;
      const G u32 *aw = (const G u32 *)xj;
      const G float *da = (const G float *)(xj + 32u * nb);
      u32x4 a0[GEMV_U], a1[GEMV_U];
      float sc[GEMV_U];
      for (u32 k = 0; k < GEMV_U; k++) {
        a0[k] = *(const G u32x4 *)(aw + bk[k] * 8u);
        a1[k] = *(const G u32x4 *)(aw + bk[k] * 8u + 4u);
        sc[k] = sw[k] * da[bk[k]];
      }
      for (u32 k = 0; k < GEMV_U; k++) {
        const u32 wq[8] = {w0[k].x, w0[k].y, w0[k].z, w0[k].w, w1[k].x, w1[k].y, w1[k].z, w1[k].w};
        const u32 av[8] = {a0[k].x, a0[k].y, a0[k].z, a0[k].w, a1[k].x, a1[k].y, a1[k].z, a1[k].w};
        const Mem qm = {wq}, am = {av};
        const int dot = (int)ie_q8q8_block(qm, 0u, am, 0u);
        acc[j] += ok[k] ? sc[k] * (float)dot : 0.0f;
      }
    }
  }
  for (u32 j = 0; j < GEMV_T; j++) {
    if (j >= T) break;
    const float a = wave_tree_f(acc[j]);
    if (l == 0u) y[j * ys + r] = epilogue(a, r, bias, res ? res + j * rs : res);
  }
}

/* ie_gemv_q8q8_t for few rows (Qwen3.5's 96-row beta/alpha) spread over more workgroups: workgroups
 * part * gr .. part * gr + gr - 1 (gr = the row groups, ie_gemv_ngroups) do the tokens part * tpw ..
 * part * tpw + tpw - 1 (tpw <= Q8TS_T) of the same rows, each wave one row. Every (row, token) runs the
 * code of ie_gemv_q8q8_t, so outputs are bitwise the same; the weights are read once per part (they are small
 * and sit in cache), the waves in flight go up and each wave's chain of loads gets shorter. */
#define Q8TS_T 4u
KERNEL ie_gemv_q8q8_ts(const G u32 *qw, const G f16 *qs, const G u8 *xq, G float *y, u32 rows, u32 nb,
                       const G float *bias, const G float *res, u32 T, u32 xs, u32 ys, u32 rs, u32 gr, u32 tpw) {
  const u32 part = wgid() / gr, g = wgid() - part * gr, j0 = part * tpw;
#ifdef IE_DBG_SKIP_Q8
  return; /* debug: time a verify without this kernel's work (wrong outputs) */
#endif
  if (j0 >= T) return; /* uniform: grid padding */
  const u32 jn = T - j0 < tpw ? T - j0 : tpw;
  const u32 r = ie_gemv_row(g, tid() >> 5), l = lane();
  if (r >= rows) return;
  float acc[Q8TS_T];
  for (u32 j = 0; j < Q8TS_T; j++) acc[j] = 0.0f;
  for (u32 t = 0; ie_lane_blk(l, t) < nb; t += GEMV_U) {
    u32x4 w0[GEMV_U], w1[GEMV_U];
    float sw[GEMV_U];
    int ok[GEMV_U];
    u32 bk[GEMV_U];
    for (u32 k = 0; k < GEMV_U; k++) {
      ok[k] = ie_lane_blk(l, t + k) < nb;
      const u32 b = ok[k] ? ie_lane_blk(l, t + k) : ie_lane_blk(l, t);
      bk[k] = b;
      const G u32 *wp = qw + ie_q8_dst_word(r, b, 0u, nb);
      w0[k] = *(const G u32x4 *)wp;
      w1[k] = *(const G u32x4 *)(wp + 4u);
      sw[k] = (float)qs[ie_q8_dst_scale(r, b, nb)];
    }
    for (u32 j = 0; j < Q8TS_T; j++) {
      if (j >= jn) break; /* uniform */
      const G u8 *xj = xq + (j0 + j) * xs;
      const G u32 *aw = (const G u32 *)xj;
      const G float *da = (const G float *)(xj + 32u * nb);
      u32x4 a0[GEMV_U], a1[GEMV_U];
      float sc[GEMV_U];
      for (u32 k = 0; k < GEMV_U; k++) {
        a0[k] = *(const G u32x4 *)(aw + bk[k] * 8u);
        a1[k] = *(const G u32x4 *)(aw + bk[k] * 8u + 4u);
        sc[k] = sw[k] * da[bk[k]];
      }
      for (u32 k = 0; k < GEMV_U; k++) {
        const u32 wq[8] = {w0[k].x, w0[k].y, w0[k].z, w0[k].w, w1[k].x, w1[k].y, w1[k].z, w1[k].w};
        const u32 av[8] = {a0[k].x, a0[k].y, a0[k].z, a0[k].w, a1[k].x, a1[k].y, a1[k].z, a1[k].w};
        const Mem qm = {wq}, am = {av};
        const int dot = (int)ie_q8q8_block(qm, 0u, am, 0u);
        acc[j] += ok[k] ? sc[k] * (float)dot : 0.0f;
      }
    }
  }
  for (u32 j = 0; j < Q8TS_T; j++) {
    if (j >= jn) break;
    const float a = wave_tree_f(acc[j]);
    if (l == 0u) y[(j0 + j) * ys + r] = epilogue(a, r, bias, res ? res + (j0 + j) * rs : res);
  }
}


/* The multi-token GEMV for many tokens (prompt chunks): wave v of
 * workgroup g does the 4 rows 4 (8 g + v) .. + 3 (32 rows per workgroup),
 * so each activation load serves 4 rows (4 times less cache traffic than
 * ie_gemv_q8q8_t). For each (row, token) the arithmetic and its order are
 * those of ie_gemv_q8q8: the same lane blocks, the same block dot product,
 * the same reduction. */
#ifndef GEMV_R
#define GEMV_R 4u
#endif
#ifndef TR_NT
#define TR_NT 0
#endif
KERNEL_HEAVY ie_gemv_q8q8_tr(const G u32 *qw, const G f16 *qs, const G u8 *xq, G float *y, u32 rows, u32 nb,
                       const G float *bias, const G float *res, u32 T, u32 xs, u32 ys, u32 rs) {
#pragma clang fp contract(off) /* no fused multiply-add: the same rounding as ie_gemv_q8q8 */
  const u32 r0 = (wgid() * 8u + (tid() >> 5)) * GEMV_R, l = lane();
  if (r0 >= rows) return;
#ifdef MKS_INKLING_VER
#define Q8TR_CT 8u
  for (u32 T_rem_ = T; T_rem_ > 0u; ) {
    T = T_rem_ < Q8TR_CT ? T_rem_ : Q8TR_CT;
#else
#define Q8TR_CT GEMV_T
#endif
  float acc[GEMV_R][Q8TR_CT];
#pragma unroll
  for (u32 q = 0; q < GEMV_R; q++)
#pragma unroll
    for (u32 j = 0; j < Q8TR_CT; j++) acc[q][j] = 0.0f;
  for (u32 t = 0; ie_lane_blk(l, t) < nb; t++) {
    const u32 b = ie_lane_blk(l, t);
    u32x4 w0[GEMV_R], w1[GEMV_R];
    float sw[GEMV_R];
#pragma unroll
    for (u32 q = 0; q < GEMV_R; q++) {
      const u32 r = r0 + q < rows ? r0 + q : r0; /* a row past the end: row r0 again, not stored */
      const G u32 *wp = qw + ie_q8_dst_word(r, b, 0u, nb);
      w0[q] = *(const G u32x4 *)wp;
      w1[q] = *(const G u32x4 *)(wp + 4u);
      sw[q] = (float)qs[ie_q8_dst_scale(r, b, nb)];
    }
#pragma unroll
    for (u32 j = 0; j < Q8TR_CT; j++) {
      if (j < T) { /* uniform */
        const G u8 *xj = xq + j * xs;
        const G u32 *aw = (const G u32 *)xj;
        const u32x4 a0 = *(const G u32x4 *)(aw + b * 8u), a1 = *(const G u32x4 *)(aw + b * 8u + 4u);
        const float da = ((const G float *)(xj + 32u * nb))[b];
        const u32 av[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
#pragma unroll
        for (u32 q = 0; q < GEMV_R; q++) {
          const u32 wq[8] = {w0[q].x, w0[q].y, w0[q].z, w0[q].w, w1[q].x, w1[q].y, w1[q].z, w1[q].w};
          const Mem qm = {wq}, am = {av};
          const int dot = (int)ie_q8q8_block(qm, 0u, am, 0u);
          const float sc = sw[q] * da;
          acc[q][j] = acc[q][j] + sc * (float)dot;
        }
      }
    }
  }
#pragma unroll
  for (u32 q = 0; q < GEMV_R; q++) {
    const u32 r = r0 + q;
#pragma unroll
    for (u32 j = 0; j < Q8TR_CT; j++) {
      if (j < T) {
        const float v = wave_tree_f(acc[q][j]);
        if (l == 0u && r < rows) y[j * ys + r] = epilogue(v, r, bias, res ? res + j * rs : res);
      }
    }
  }
#ifdef MKS_INKLING_VER
    if (T_rem_ <= Q8TR_CT) break;
    T_rem_ -= Q8TR_CT;
    xq += (unsigned long)Q8TR_CT * xs;
    y += (unsigned long)Q8TR_CT * ys;
    if (res) res += (unsigned long)Q8TR_CT * rs;
  }
#endif
#undef Q8TR_CT
}


/* Prompt chunks of many tokens: Y = W X with the matrix instruction
 * v_wmma_i32_16x16x16_iu8 (int8 x int8 -> int32, 16 x 16 x 16 per wave).
 * Lane layout (gfx12, checked by tools/wmma_test.c): A: lane l holds row
 * l % 16, K bytes 8 (l / 16) .. + 7; B: lane l holds token l % 16, the same
 * K bytes; D: lane l, element v = row 8 (l / 16) + v, token l % 16.
 *
 * Workgroup tile: 128 rows x 64 tokens. K goes in chunks of GM_KB blocks of
 * 32: the workgroup copies the weight tile (128 rows x GM_KB x 32 bytes,
 * 16-byte loads, each row's bytes are contiguous), the activation tile and
 * both scale tiles into LDS; then wave w does rows 32 (w % 4) .. + 31 and
 * tokens 32 (w / 4) .. + 31: 2 x 2 WMMA tiles, two WMMA (K = 16 each) per
 * block give the exact int32 block dot product of each (row, token), then
 * acc += (scale_w * scale_x) * dot, the blocks in order. The token tiles of
 * one row tile are next to each other in the grid, so they read W from the
 * cache: W comes from memory about once. The float sums are in a different
 * order than in ie_gemv_q8q8, so the results are close to (about 1e-7
 * relative), not bitwise equal to, the one-token results. */
typedef int v2i __attribute__((ext_vector_type(2)));
typedef int v8i __attribute__((ext_vector_type(8)));
#ifndef GM_KB
#define GM_KB 4u /* blocks of 32 per K chunk */
#endif
/* Workgroup tile GM_R rows x GM_T tokens; each wave GM_WI x GM_WJ WMMA tiles
 * (16 x 16 each); the 8 waves form a (GM_R / 16 GM_WI) x (GM_T / 16 GM_WJ)
 * grid. src/hip.c uses the same GM_R and GM_T for the launch grid. */
#ifndef GM_R
#define GM_R 128u
#endif
#ifndef GM_T
#define GM_T 64u
#endif
#ifndef GM_WI
#define GM_WI 2u
#endif
#ifndef GM_WJ
#define GM_WJ 2u
#endif
#define GM_WROWS (GM_R / (16u * GM_WI)) /* waves along the rows */
#define GM_LS (GM_KB * 32u + 16u) /* LDS row stride, bytes (padded: fewer bank conflicts, 16-byte aligned) */
#ifndef GM_NBUF
#define GM_NBUF 1u /* LDS stages: 2 = double buffer (one barrier per K chunk; measured slower: half the workgroups per CU) */
#endif
static LDS u8 gm_w[GM_NBUF][GM_R * GM_LS];
static LDS u8 gm_x[GM_NBUF][GM_T * GM_LS];
static LDS float gm_sw[GM_NBUF][GM_KB * GM_R], gm_sx[GM_NBUF][GM_T * GM_KB]; /* gm_sw[k][row]: 8 rows in 2 16-byte reads */
typedef float f8 __attribute__((ext_vector_type(8)));
#define GM_NSX ((GM_T * GM_KB + NT - 1u) / NT)
KERNEL ie_gemm_q8(const G u32 *qw, const G f16 *qs, const G u8 *xq, G float *y, u32 rows, u32 nb, const G float *bias,
                  const G float *res, u32 T, u32 xs, u32 ys, u32 rs) {
  const u32 ntt = (T + GM_T - 1u) / GM_T, tt = wgid() % ntt, rt = wgid() / ntt, t0 = tid(), w = t0 >> 5, l = lane();
  const u32 rbase = rt * GM_R, tbase = tt * GM_T, h = l >> 4;
  const u32 wr = 16u * GM_WI * (w % GM_WROWS), wt = 16u * GM_WJ * (w / GM_WROWS); /* this wave's rows and tokens */
  f8 acc[GM_WI][GM_WJ];
#pragma unroll
  for (u32 i = 0; i < GM_WI; i++)
#pragma unroll
    for (u32 j = 0; j < GM_WJ; j++) acc[i][j] = (f8)(0.0f);
  /* Software pipeline: the global loads of K chunk n + 1 go out (into
   * registers) before the WMMA of chunk n, and (GM_NBUF = 2) are stored into
   * the other LDS buffer after it: one barrier per chunk. Thread t0 copies
   * the pieces t0 + 256 i. */
  u32x4 rw[GM_R * 8u / NT], rx[GM_T * 8u / NT];
  float rsw[GM_R * GM_KB / NT], rsx[GM_NSX];
#define GM_FETCH(kb0_)                                                                                          \
  do {                                                                                                          \
    const u32 kbf = (kb0_), nkf = nb - kbf < GM_KB ? nb - kbf : GM_KB;                                          \
    _Pragma("unroll") for (u32 i = 0; i < GM_R * 8u / NT; i++) {                                                \
      const u32 p = t0 + NT * i, r = p >> 3, pc = p & 7u, gr = rbase + r < rows ? rbase + r : rows - 1u;        \
      if (pc < 2u * nkf) rw[i] = *(const G u32x4 *)(qw + ie_q8_dst_word(gr, kbf, 0u, nb) + pc * 4u);            \
    }                                                                                                           \
    _Pragma("unroll") for (u32 i = 0; i < GM_T * 8u / NT; i++) {                                                \
      const u32 p = t0 + NT * i, tk = p >> 3, pc = p & 7u, gt = tbase + tk < T ? tbase + tk : T - 1u;           \
      if (pc < 2u * nkf) rx[i] = *(const G u32x4 *)(xq + (unsigned long)gt * xs + kbf * 32u + pc * 16u);       \
    }                                                                                                           \
    _Pragma("unroll") for (u32 i = 0; i < GM_R * GM_KB / NT; i++) {                                             \
      const u32 p = t0 + NT * i, k = p / GM_R, r = p % GM_R, gr = rbase + r < rows ? rbase + r : rows - 1u;     \
      if (k < nkf) rsw[i] = (float)qs[ie_q8_dst_scale(gr, kbf + k, nb)];                                       \
    }                                                                                                           \
    _Pragma("unroll") for (u32 i = 0; i < GM_NSX; i++) {                                                        \
      const u32 p = t0 + NT * i, tk = p / GM_KB, k = p % GM_KB, gt = tbase + tk < T ? tbase + tk : T - 1u;      \
      if (p < GM_T * GM_KB && k < nkf) rsx[i] = ((const G float *)(xq + (unsigned long)gt * xs + 32u * nb))[kbf + k]; \
    }                                                                                                           \
  } while (0)
#define GM_STORE(bf_, kb0_)                                                                                     \
  do {                                                                                                          \
    const u32 nks = nb - (kb0_) < GM_KB ? nb - (kb0_) : GM_KB;                                                  \
    _Pragma("unroll") for (u32 i = 0; i < GM_R * 8u / NT; i++) {                                                \
      const u32 p = t0 + NT * i;                                                                                \
      if ((p & 7u) < 2u * nks) *(LDSP u32x4 *)(gm_w[bf_] + (p >> 3) * GM_LS + (p & 7u) * 16u) = rw[i];          \
    }                                                                                                           \
    _Pragma("unroll") for (u32 i = 0; i < GM_T * 8u / NT; i++) {                                                \
      const u32 p = t0 + NT * i;                                                                                \
      if ((p & 7u) < 2u * nks) *(LDSP u32x4 *)(gm_x[bf_] + (p >> 3) * GM_LS + (p & 7u) * 16u) = rx[i];          \
    }                                                                                                           \
    _Pragma("unroll") for (u32 i = 0; i < GM_R * GM_KB / NT; i++) gm_sw[bf_][t0 + NT * i] = rsw[i];            \
    _Pragma("unroll") for (u32 i = 0; i < GM_NSX; i++)                                                          \
      if (t0 + NT * i < GM_T * GM_KB) gm_sx[bf_][t0 + NT * i] = rsx[i];                                         \
  } while (0)
  GM_FETCH(0u);
  GM_STORE(0u, 0u);
  lbarrier();
  u32 bf = 0;
  for (u32 kb0 = 0; kb0 < nb; kb0 += GM_KB) {
    const u32 nk = nb - kb0 < GM_KB ? nb - kb0 : GM_KB;
    const int more = kb0 + GM_KB < nb;
    if (more) GM_FETCH(kb0 + GM_KB); /* in flight during the math below */
    const LDSP u8 *lw = gm_w[bf], *lx = gm_x[bf];
    const LDSP float *lsw = gm_sw[bf], *lsx = gm_sx[bf];
    for (u32 k = 0; k < nk; k++) {
      v2i a0[GM_WI], a1[GM_WI], b0[GM_WJ], b1[GM_WJ];
#pragma unroll
      for (u32 i = 0; i < GM_WI; i++) {
        const LDSP u8 *pa = lw + (wr + 16u * i + (l & 15u)) * GM_LS + k * 32u + 8u * h;
        a0[i] = *(const LDSP v2i *)pa, a1[i] = *(const LDSP v2i *)(pa + 16u);
      }
#pragma unroll
      for (u32 j = 0; j < GM_WJ; j++) {
        const LDSP u8 *pb = lx + (wt + 16u * j + (l & 15u)) * GM_LS + k * 32u + 8u * h;
        b0[j] = *(const LDSP v2i *)pb, b1[j] = *(const LDSP v2i *)(pb + 16u);
      }
      /* all WMMA of the block first (independent tiles), then the scaling.
       * The int32 sums start at the bits of 12582912.0f (0x4B400000): the
       * result read as float is exactly 12582912 + dot (|dot| <= 32 * 127 *
       * 127 < 2^22), so one exact subtraction gives the dot as a float. */
      const v8i zm = (v8i)(0x4B400000);
      v8i c[GM_WI][GM_WJ];
#pragma unroll
      for (u32 i = 0; i < GM_WI; i++)
#pragma unroll
        for (u32 j = 0; j < GM_WJ; j++) c[i][j] = IE_WMMA_IU8(1, a0[i], 1, b0[j], zm, 0);
#pragma unroll
      for (u32 i = 0; i < GM_WI; i++)
#pragma unroll
        for (u32 j = 0; j < GM_WJ; j++) c[i][j] = IE_WMMA_IU8(1, a1[i], 1, b1[j], c[i][j], 0);
      f8 sw[GM_WI];
#pragma unroll
      for (u32 i = 0; i < GM_WI; i++) sw[i] = *(const LDSP f8 *)(lsw + k * GM_R + wr + 16u * i + 8u * h);
#pragma unroll
      for (u32 j = 0; j < GM_WJ; j++) {
        const float dx = lsx[(wt + 16u * j + (l & 15u)) * GM_KB + k];
#pragma unroll
        for (u32 i = 0; i < GM_WI; i++) acc[i][j] += (sw[i] * dx) * (__builtin_bit_cast(f8, c[i][j]) - 12582912.0f);
      }
    }
    if (GM_NBUF == 2u) {
      if (more) GM_STORE(bf ^ 1u, kb0 + GM_KB); /* the other buffer: nobody reads it in this chunk */
      lbarrier();
      bf ^= 1u;
    } else {
      lbarrier(); /* the tiles are read before the next chunk overwrites them */
      if (more) GM_STORE(0u, kb0 + GM_KB);
      lbarrier();
    }
  }
#pragma unroll
  for (u32 i = 0; i < GM_WI; i++)
#pragma unroll
    for (u32 j = 0; j < GM_WJ; j++) {
      const u32 t = tbase + wt + 16u * j + (l & 15u);
      if (t >= T) continue;
      for (u32 v = 0; v < 8u; v++) {
        const u32 r = rbase + wr + 16u * i + 8u * h + v;
        if (r < rows) y[t * ys + r] = epilogue(acc[i][j][v], r, bias, res ? res + t * rs : res);
      }
    }
#undef GM_FETCH
#undef GM_STORE
}

/* ie_gemm_q8r: the same product, weights straight from memory into the
 * registers of the wave that uses them (no LDS for W). Each wave owns
 * GR_WI x 16 rows and all GR_T tokens of the workgroup tile, so no other
 * wave needs its weights; only the activations (used by all waves) and the
 * scales go through LDS (double buffered: one barrier per K chunk). The
 * weights of the next K chunk are loaded into registers during the math of
 * the current one.
 * K order inside a 32-byte block: lane half h takes bytes 16 h .. 16 h + 7
 * for the first WMMA and 16 h + 8 .. + 15 for the second (one 16-byte read
 * per lane and block). A and B use the same order and each byte is used
 * once, so the block dot product is the same exact int32. */
#ifndef GR_WI
#define GR_WI 2u /* row tiles (16 rows) per wave */
#endif
#ifndef GR_T
#define GR_T 64u /* tokens per workgroup tile (all waves) */
#endif
#ifndef GR_KB
#define GR_KB 4u
#endif
#define GR_R (8u * 16u * GR_WI) /* rows per workgroup */
#define GR_WJ (GR_T / 16u)
#define GR_SPT (GR_R >= NT ? GR_R / NT : 1u) /* weight scale rows per thread */
#define GR_LS (GR_KB * 32u + 16u) /* LDS row stride, bytes */
static LDS u8 gr_x[2][GR_T * GR_LS] __attribute__((aligned(16)));
static LDS float gr_sw[2][GR_KB * GR_R] __attribute__((aligned(32))), gr_sx[2][GR_T * GR_KB];
KERNEL ie_gemm_q8r(const G u32 *qw, const G f16 *qs, const G u8 *xq, G float *y, u32 rows, u32 nb, const G float *bias,
                   const G float *res, u32 T, u32 xs, u32 ys, u32 rs) {
  /* nb % GR_KB == 0 (src/hip.c checks): no partial K chunk */
  const u32 ntt = (T + GR_T - 1u) / GR_T, tt = wgid() % ntt, rt = wgid() / ntt, t0 = tid(), w = t0 >> 5, l = lane();
  const u32 rbase = rt * GR_R, tbase = tt * GR_T, h = l >> 4, wr = 16u * GR_WI * w;
  f8 acc[GR_WI][GR_WJ];
#pragma unroll
  for (u32 i = 0; i < GR_WI; i++)
#pragma unroll
    for (u32 j = 0; j < GR_WJ; j++) acc[i][j] = (f8)(0.0f);
  /* the addresses of chunk 0 (rows and tokens past the end are clamped:
   * computed, not stored); chunk kb0 adds kb0 * 32 bytes (scales: kb0) */
  const G u8 *wp[GR_WI];
#pragma unroll
  for (u32 i = 0; i < GR_WI; i++) {
    const u32 r = rbase + wr + 16u * i + (l & 15u);
    wp[i] = (const G u8 *)qw + (unsigned long)(r < rows ? r : rows - 1u) * nb * 32u + 16u * h;
  }
  const G u8 *xp[GR_T * 8u / NT];
#pragma unroll
  for (u32 i = 0; i < GR_T * 8u / NT; i++) {
    const u32 p = t0 + NT * i, tk = p >> 3, gt = tbase + tk < T ? tbase + tk : T - 1u;
    xp[i] = xq + (unsigned long)gt * xs + (p & 7u) * 16u;
  }
  const u32 sr = rbase + t0 * GR_SPT; /* scale rows of this thread: GR_SPT consecutive (threads t0 * GR_SPT < GR_R) */
  const G f16 *swp = qs + (unsigned long)(sr < rows ? sr : rows - 1u) * nb; /* idle threads: a valid row */
  const u32 sxt = tbase + t0 / GR_KB;
  const G float *sxp = (const G float *)(xq + (unsigned long)(sxt < T ? sxt : T - 1u) * xs + 32u * nb) + t0 % GR_KB;
  u32x4 wa[GR_KB][GR_WI], wn[GR_KB][GR_WI]; /* weights: current chunk, next chunk */
  u32x4 rx[GR_T * 8u / NT];
  f16 rsw[GR_SPT][GR_KB];
  float rsx;
#define GR_FETCH_W(dst_, kb0_)                                                                                  \
  _Pragma("unroll") for (u32 k = 0; k < GR_KB; k++)                                                             \
    _Pragma("unroll") for (u32 i = 0; i < GR_WI; i++) dst_[k][i] = *(const G u32x4 *)(wp[i] + ((kb0_) + k) * 32u);
#define GR_FETCH_X(kb0_)                                                                                        \
  do {                                                                                                          \
    _Pragma("unroll") for (u32 i = 0; i < GR_T * 8u / NT; i++) rx[i] = *(const G u32x4 *)(xp[i] + (kb0_) * 32u); \
    _Pragma("unroll") for (u32 q = 0; q < GR_SPT; q++) {                                                        \
      const u32 r = sr + q < rows ? q : 0u;                                                                     \
      _Pragma("unroll") for (u32 k = 0; k < GR_KB; k++) rsw[q][k] = swp[(unsigned long)r * nb + (kb0_) + k];   \
    }                                                                                                           \
    rsx = t0 < GR_T * GR_KB ? sxp[(kb0_)] : 0.0f;                                                               \
  } while (0)
#define GR_STORE_X(bf_)                                                                                         \
  do {                                                                                                          \
    _Pragma("unroll") for (u32 i = 0; i < GR_T * 8u / NT; i++) {                                                \
      const u32 p = t0 + NT * i;                                                                                \
      *(LDSP u32x4 *)(gr_x[bf_] + (p >> 3) * GR_LS + (p & 7u) * 16u) = rx[i];                                   \
    }                                                                                                           \
    if (t0 * GR_SPT < GR_R) _Pragma("unroll") for (u32 q = 0; q < GR_SPT; q++)                                   \
      _Pragma("unroll") for (u32 k = 0; k < GR_KB; k++) gr_sw[bf_][k * GR_R + t0 * GR_SPT + q] = (float)rsw[q][k]; \
    if (t0 < GR_T * GR_KB) gr_sx[bf_][t0] = rsx;                                                                \
  } while (0)
  GR_FETCH_W(wa, 0u);
  GR_FETCH_X(0u);
  GR_STORE_X(0u);
  barrier();
  u32 bf = 0;
#pragma unroll 1
  for (u32 kb0 = 0; kb0 < nb; kb0 += GR_KB) {
    const int more = kb0 + GR_KB < nb;
    if (more) { /* in flight during the math below */
      GR_FETCH_W(wn, kb0 + GR_KB);
      GR_FETCH_X(kb0 + GR_KB);
    }
    const LDSP u8 *lx = gr_x[bf];
    const LDSP float *lsw = gr_sw[bf], *lsx = gr_sx[bf];
    const u32 nk = nb - kb0 < GR_KB ? nb - kb0 : GR_KB; /* = GR_KB; the branch keeps the blocks apart for the scheduler */
#pragma unroll
    for (u32 k = 0; k < GR_KB; k++) {
      if (k >= nk) break;
      u32x4 b[GR_WJ];
#pragma unroll
      for (u32 j = 0; j < GR_WJ; j++) b[j] = *(const LDSP u32x4 *)(lx + (16u * j + (l & 15u)) * GR_LS + k * 32u + 16u * h);
      const v8i zm = (v8i)(0x4B400000); /* see ie_gemm_q8 */
      float dx[GR_WJ];
#pragma unroll
      for (u32 j = 0; j < GR_WJ; j++) dx[j] = lsx[(16u * j + (l & 15u)) * GR_KB + k];
#pragma unroll
      for (u32 i = 0; i < GR_WI; i++) { /* one row tile at a time (fewer registers) */
        v8i c[GR_WJ];
        const v2i a0 = {(int)wa[k][i].x, (int)wa[k][i].y}, a1 = {(int)wa[k][i].z, (int)wa[k][i].w};
#pragma unroll
        for (u32 j = 0; j < GR_WJ; j++) {
          const v2i b0 = {(int)b[j].x, (int)b[j].y};
          c[j] = IE_WMMA_IU8(1, a0, 1, b0, zm, 0);
        }
#pragma unroll
        for (u32 j = 0; j < GR_WJ; j++) {
          const v2i b1 = {(int)b[j].z, (int)b[j].w};
          c[j] = IE_WMMA_IU8(1, a1, 1, b1, c[j], 0);
        }
        const f8 sw = *(const LDSP f8 *)(lsw + k * GR_R + wr + 16u * i + 8u * h);
#pragma unroll
        for (u32 j = 0; j < GR_WJ; j++) acc[i][j] += (sw * dx[j]) * (__builtin_bit_cast(f8, c[j]) - 12582912.0f);
      }
      __builtin_amdgcn_sched_barrier(0); /* keep the blocks apart: the scheduler otherwise overlaps them and spills */
    }
    if (more) GR_STORE_X(bf ^ 1u); /* nobody reads that buffer in this chunk */
    lbarrier();
    bf ^= 1u;
#pragma unroll
    for (u32 k = 0; k < GR_KB; k++)
#pragma unroll
      for (u32 i = 0; i < GR_WI; i++) wa[k][i] = wn[k][i];
  }
#pragma unroll
  for (u32 i = 0; i < GR_WI; i++)
#pragma unroll
    for (u32 j = 0; j < GR_WJ; j++) {
      const u32 t = tbase + 16u * j + (l & 15u);
      if (t >= T) continue;
      for (u32 v = 0; v < 8u; v++) {
        const u32 r = rbase + wr + 16u * i + 8u * h + v;
        if (r < rows) y[t * ys + r] = epilogue(acc[i][j][v], r, bias, res ? res + t * rs : res);
      }
    }
#undef GR_FETCH_W
#undef GR_FETCH_X
#undef GR_STORE_X
}

/* ie_gemm_q4kr: ie_gemm_q8r for MAT_Q4K weights (nb % 8 == 0). Each lane
 * reads the whole 16-byte nibble block and takes the low (lane half 0:
 * weights 0..15) or high nibbles (weights 16..31), values 0..15: the WMMA
 * gives dq = sum q a exactly; then acc += da ((d sc) dq - (dmin mn) asum).
 * Not bitwise equal to ie_gemv_q4kq8 (another order of the float sums). */
#ifndef GK_WI
#define GK_WI 1u /* row tiles per wave (fewer registers than ie_gemm_q8r: 4 more VALU terms) */
#endif
#ifndef GK_T
#define GK_T 64u
#endif
#define GK_KB 4u
#define GK_R (8u * 16u * GK_WI)
#define GK_WJ (GK_T / 16u)
#define GK_LS (GK_KB * 32u + 16u)
static LDS u8 gk_x[2][GK_T * GK_LS] __attribute__((aligned(16)));
static LDS float gk_sw[2][GK_KB * GK_R] __attribute__((aligned(32))), gk_sx[2][GK_T * GK_KB];
static LDS float gk_mw[2][GK_KB * GK_R] __attribute__((aligned(32)));
/* the min term - sum over blocks of (dmin mn) (da asum) is a small matrix
 * product (K = the blocks): fp16 operands per chunk (row r: -dmin mn of
 * its GK_KB blocks; token t: da asum), one fp16 WMMA per chunk adds it to
 * the f32 sums. fp16 rounding: relative 2^-11 on each of the two factors
 * (far below the 4-bit weight and 8-bit activation rounding). */
typedef _Float16 hk8 __attribute__((ext_vector_type(8)));
typedef _Float16 hk4 __attribute__((ext_vector_type(4)));
static LDS hk4 gk_mh[2][GK_R], gk_sh[2][GK_T];
KERNEL ie_gemm_q4kr(const G u32 *qw, const G u16 *qs, const G u8 *xq, G float *y, u32 rows, u32 nb, const G float *bias,
                   const G float *res, u32 T, u32 xs, u32 ys, u32 rs) {
  /* nb % GK_KB == 0 (src/hip.c checks): no partial K chunk */
  const u32 ntt = (T + GK_T - 1u) / GK_T, tt = wgid() % ntt, rt = wgid() / ntt, t0 = tid(), w = t0 >> 5, l = lane();
  const u32 rbase = rt * GK_R, tbase = tt * GK_T, h = l >> 4, wr = 16u * GK_WI * w;
  f8 acc[GK_WI][GK_WJ];
#pragma unroll
  for (u32 i = 0; i < GK_WI; i++)
#pragma unroll
    for (u32 j = 0; j < GK_WJ; j++) acc[i][j] = (f8)(0.0f);
  /* the addresses of chunk 0 (rows and tokens past the end are clamped:
   * computed, not stored); chunk kb0 adds kb0 * 32 bytes (scales: kb0) */
  const G u8 *wp[GK_WI];
#pragma unroll
  for (u32 i = 0; i < GK_WI; i++) {
    const u32 r = rbase + wr + 16u * i + (l & 15u);
    wp[i] = (const G u8 *)qw + (unsigned long)(r < rows ? r : rows - 1u) * nb * 16u; /* the whole 16-byte nibble block */
  }
  const G u8 *xp[GK_T * 8u / NT];
#pragma unroll
  for (u32 i = 0; i < GK_T * 8u / NT; i++) {
    const u32 p = t0 + NT * i, tk = p >> 3, gt = tbase + tk < T ? tbase + tk : T - 1u;
    xp[i] = xq + (unsigned long)gt * xs + (p & 7u) * 16u;
  }
  const u32 sr = rbase + t0 * 1u; /* scale rows of this thread: 1u consecutive (threads t0 * 1u < GK_R) */
  const u32 srr = sr < rows ? sr : rows - 1u; /* idle threads: a valid row */
  const G u16 *swp = qs + (unsigned long)srr * nb;
  const G f16 *ddp = (const G f16 *)qs + (unsigned long)rows * nb + (unsigned long)srr * (nb >> 3) * 2u;
  const u32 sxt = tbase + t0 / GK_KB;
  const G float *sxp = (const G float *)(xq + (unsigned long)(sxt < T ? sxt : T - 1u) * xs + 32u * nb) + t0 % GK_KB;
  const G int *sap = (const G int *)(xq + (unsigned long)(sxt < T ? sxt : T - 1u) * xs + 36u * nb) + t0 % GK_KB;
  u32x4 wa[GK_KB][GK_WI], wn[GK_KB][GK_WI]; /* weights: current chunk, next chunk */
  u32x4 rx[GK_T * 8u / NT];
  u16 rsw[GK_KB];
  f16 rdd[2];
  float rsx;
  int rsa; /* asum as loaded: converted at the store, so the fetch does not wait for its loads */
#define GK_FETCH_W(dst_, kb0_)                                                                                  \
  _Pragma("unroll") for (u32 k = 0; k < GK_KB; k++)                                                             \
    _Pragma("unroll") for (u32 i = 0; i < GK_WI; i++) dst_[k][i] = *(const G u32x4 *)(wp[i] + ((kb0_) + k) * 16u);
#define GK_FETCH_X(kb0_)                                                                                        \
  do {                                                                                                          \
    _Pragma("unroll") for (u32 i = 0; i < GK_T * 8u / NT; i++) rx[i] = *(const G u32x4 *)(xp[i] + (kb0_) * 32u); \
    _Pragma("unroll") for (u32 k = 0; k < GK_KB; k++) rsw[k] = swp[(kb0_) + k];                                 \
    rdd[0] = ddp[((kb0_) >> 3) * 2u], rdd[1] = ddp[((kb0_) >> 3) * 2u + 1u]; /* GK_KB divides 8: one super-block */ \
    rsa = t0 < GK_T * GK_KB ? sap[(kb0_)] : 0;                                                                 \
    rsx = t0 < GK_T * GK_KB ? sxp[(kb0_)] : 0.0f;                                                               \
  } while (0)
#define GK_STORE_X(bf_)                                                                                         \
  do {                                                                                                          \
    _Pragma("unroll") for (u32 i = 0; i < GK_T * 8u / NT; i++) {                                                \
      const u32 p = t0 + NT * i;                                                                                \
      *(LDSP u32x4 *)(gk_x[bf_] + (p >> 3) * GK_LS + (p & 7u) * 16u) = rx[i];                                   \
    }                                                                                                           \
    if (t0 < GK_R) {                                                                                            \
      hk4 mh_;                                                                                                  \
      _Pragma("unroll") for (u32 k = 0; k < GK_KB; k++) {                                                       \
        gk_sw[bf_][k * GK_R + t0] = (float)rdd[0] * (float)(rsw[k] & 63u);                                     \
        mh_[k] = (f16)(-((float)rdd[1] * (float)(rsw[k] >> 8)));                                                \
      }                                                                                                         \
      gk_mh[bf_][t0] = mh_;                                                                                     \
    }                                                                                                           \
    if (t0 < GK_T * GK_KB) ((LDSP f16 *)gk_sh[bf_])[t0] = (f16)((float)rsa * rsx);                                    \
    if (t0 < GK_T * GK_KB) gk_sx[bf_][t0] = rsx;                                                                \
  } while (0)
  GK_FETCH_W(wa, 0u);
  GK_FETCH_X(0u);
  GK_STORE_X(0u);
  barrier();
  u32 bf = 0;
#pragma unroll 1
  for (u32 kb0 = 0; kb0 < nb; kb0 += GK_KB) {
    const int more = kb0 + GK_KB < nb;
    if (more) { /* in flight during the math below */
      GK_FETCH_W(wn, kb0 + GK_KB);
      GK_FETCH_X(kb0 + GK_KB);
    }
    const LDSP u8 *lx = gk_x[bf];
    const LDSP float *lsw = gk_sw[bf], *lsx = gk_sx[bf];
    const u32 nk = nb - kb0 < GK_KB ? nb - kb0 : GK_KB; /* = GK_KB; the branch keeps the blocks apart for the scheduler */
#pragma unroll
    for (u32 k = 0; k < GK_KB; k++) {
      if (k >= nk) break;
      u32x4 b[GK_WJ];
#pragma unroll
      for (u32 j = 0; j < GK_WJ; j++) b[j] = *(const LDSP u32x4 *)(lx + (16u * j + (l & 15u)) * GK_LS + k * 32u + 16u * h);
      const v8i zm = (v8i)(0x4B400000); /* see ie_gemm_q8 */
      float dx[GK_WJ];
#pragma unroll
      for (u32 j = 0; j < GK_WJ; j++) dx[j] = lsx[(16u * j + (l & 15u)) * GK_KB + k];
#pragma unroll
      for (u32 i = 0; i < GK_WI; i++) { /* one row tile at a time (fewer registers) */
        v8i c[GK_WJ];
        /* lane half h: weights 16 h .. 16 h + 15 = the low (h = 0) or high nibbles of the 16 bytes */
        const u32x4 nb4 = h ? (wa[k][i] >> 4) & 0x0F0F0F0Fu : wa[k][i] & 0x0F0F0F0Fu;
        const v2i a0 = {(int)nb4.x, (int)nb4.y}, a1 = {(int)nb4.z, (int)nb4.w};
#pragma unroll
        for (u32 j = 0; j < GK_WJ; j++) {
          const v2i b0 = {(int)b[j].x, (int)b[j].y};
          c[j] = IE_WMMA_IU8(1, a0, 1, b0, zm, 0);
        }
#pragma unroll
        for (u32 j = 0; j < GK_WJ; j++) {
          const v2i b1 = {(int)b[j].z, (int)b[j].w};
          c[j] = IE_WMMA_IU8(1, a1, 1, b1, c[j], 0);
        }
        const f8 sw = *(const LDSP f8 *)(lsw + k * GK_R + wr + 16u * i + 8u * h);
#pragma unroll
        for (u32 j = 0; j < GK_WJ; j++) acc[i][j] += (sw * dx[j]) * (__builtin_bit_cast(f8, c[j]) - 12582912.0f); /* (da d sc) dq */
      }
      __builtin_amdgcn_sched_barrier(0); /* keep the blocks apart: the scheduler otherwise overlaps them and spills */
    }
    { /* the min term of the chunk: lane half 0 holds K = blocks 0 .. GK_KB - 1, half 1 zeros */
      const hk4 z4 = (hk4)(0.0f);
      hk8 bm[GK_WJ];
#pragma unroll
      for (u32 j = 0; j < GK_WJ; j++) {
        const hk4 v = h ? z4 : gk_sh[bf][16u * j + (l & 15u)];
        bm[j] = (hk8){v[0], v[1], v[2], v[3], 0, 0, 0, 0};
      }
#pragma unroll
      for (u32 i = 0; i < GK_WI; i++) {
        const hk4 v = h ? z4 : gk_mh[bf][wr + 16u * i + (l & 15u)];
        const hk8 am = {v[0], v[1], v[2], v[3], 0, 0, 0, 0};
#pragma unroll
        for (u32 j = 0; j < GK_WJ; j++) acc[i][j] = IE_WMMA_F16(am, bm[j], acc[i][j]);
      }
    }
    if (more) GK_STORE_X(bf ^ 1u); /* nobody reads that buffer in this chunk */
    lbarrier();
    bf ^= 1u;
#pragma unroll
    for (u32 k = 0; k < GK_KB; k++)
#pragma unroll
      for (u32 i = 0; i < GK_WI; i++) wa[k][i] = wn[k][i];
  }
#pragma unroll
  for (u32 i = 0; i < GK_WI; i++)
#pragma unroll
    for (u32 j = 0; j < GK_WJ; j++) {
      const u32 t = tbase + 16u * j + (l & 15u);
      if (t >= T) continue;
      for (u32 v = 0; v < 8u; v++) {
        const u32 r = rbase + wr + 16u * i + 8u * h + v;
        if (r < rows) y[t * ys + r] = epilogue(acc[i][j][v], r, bias, res ? res + t * rs : res);
      }
    }
#undef GK_FETCH_W
#undef GK_FETCH_X
#undef GK_STORE_X
}

static LDS float kx_sa[2][GK_T * GK_KB] __attribute__((aligned(32))); /* ie_gemm_kx: da asum per (token, block) */
/* ie_gemm_q4kr for MAT_Q4K (kind 3), MAT_Q5K (5: the high bit added to the
 * nibble bytes) and MAT_IQ4XS (6: the nibbles mapped to the int8 table, the
 * scale d (ls - 32), no min term), by groups like ie_gexp_t: group e = grid
 * y (the pairs list[offs[e] .. offs[e + 1]), or 0 .. np - 1), workgroup =
 * GK_R rows, the pairs GK_T at a time (pair p: Q8 row X + (p / xdiv) xs,
 * output row Y + p ys, residual res + p rs, bytes). The min term in f32
 * (not the fp16 WMMA of ie_gemm_q4kr: da asum overflows fp16 for the large
 * activations of some flint layers). Not bitwise equal to decode (another
 * order of the float sums). */
KERNEL ie_gemm_kx(const G u32 *qw0, const G u16 *qs0, const G u8 *X, G u8 *Y, u32 rows, u32 nb, const G u32 *list,
                  const G u32 *offs, u32 np, u32 qwn, u32 qsn, u32 xs, u32 ys, u32 xdiv, u32 kind, const G u8 *res, u32 rs) {
  /* nb % GK_KB == 0 (src/hip.c checks): no partial K chunk */
  const u32 e = list ? tokid() : 0u;
  const u32 p0 = list ? offs[e] : tokid() * GK_T;
  const u32 p1 = list ? offs[e + 1u] : (p0 + GK_T < np ? p0 + GK_T : np);
  const u32 T = p1 > p0 ? p1 - p0 : 0u;
  const u32 rt = wgid(), t0 = tid(), w = t0 >> 5, l = lane();
  const u32 rbase = rt * GK_R, h = l >> 4, wr = 16u * GK_WI * w;
  if (T == 0u || rbase >= rows) return; /* the whole workgroup */
  const G u32 *qw = qw0 + (unsigned long)e * qwn;
  const G u16 *qs = qs0 + (unsigned long)e * qsn;
  for (u32 tbase = 0; tbase < T; tbase += GK_T) {
  /* the pair of token slot tk of this tile: its Q8 row and its output row */
#define KX_PID(tk_) (list ? list[p0 + (tk_)] : p0 + (tk_))
  f8 acc[GK_WI][GK_WJ];
#pragma unroll
  for (u32 i = 0; i < GK_WI; i++)
#pragma unroll
    for (u32 j = 0; j < GK_WJ; j++) acc[i][j] = (f8)(0.0f);
  /* the addresses of chunk 0 (rows and tokens past the end are clamped:
   * computed, not stored); chunk kb0 adds kb0 * 32 bytes (scales: kb0) */
  const G u8 *wp[GK_WI];
#pragma unroll
  for (u32 i = 0; i < GK_WI; i++) {
    const u32 r = rbase + wr + 16u * i + (l & 15u);
    wp[i] = (const G u8 *)qw + (unsigned long)(r < rows ? r : rows - 1u) * nb * 16u; /* the whole 16-byte nibble block */
  }
  const G u32 *hwp[GK_WI]; /* Q5_K: the high-bit word of each block of the lane's row */
#pragma unroll
  for (u32 i = 0; i < GK_WI; i++) {
    const u32 r = rbase + wr + 16u * i + (l & 15u);
    hwp[i] = qw + ie_q5k_hw(rows, r < rows ? r : rows - 1u, 0u, nb);
  }
  const G u8 *xp[GK_T * 8u / NT];
#pragma unroll
  for (u32 i = 0; i < GK_T * 8u / NT; i++) {
    const u32 p = t0 + NT * i, tk = p >> 3, gt = tbase + tk < T ? tbase + tk : T - 1u;
    xp[i] = X + (unsigned long)(KX_PID(gt) / xdiv) * xs + (p & 7u) * 16u;
  }
  const u32 sr = rbase + t0 * 1u; /* scale rows of this thread: 1u consecutive (threads t0 * 1u < GK_R) */
  const u32 srr = sr < rows ? sr : rows - 1u; /* idle threads: a valid row */
  const G u16 *swp = qs + (unsigned long)srr * nb;
  const G f16 *ddp = (kind == 0u || kind == 8u) ? 0 : (const G f16 *)qs + (unsigned long)rows * nb + (unsigned long)srr * (nb >> 3) * 2u;
  const u32 sxt = tbase + t0 / GK_KB;
  const G u8 *sxr = X + (unsigned long)(KX_PID(sxt < T ? sxt : T - 1u) / xdiv) * xs;
  const G float *sxp = (const G float *)(sxr + 32u * nb) + t0 % GK_KB;
  const G int *sap = (const G int *)(sxr + 36u * nb) + t0 % GK_KB;
  u32x4 wa[GK_KB][GK_WI], wn[GK_KB][GK_WI]; /* weights: current chunk, next chunk */
  u32 ha[GK_KB][GK_WI], hn[GK_KB][GK_WI];    /* Q5_K high bits: current, next */
  u32x4 rx[GK_T * 8u / NT];
  u16 rsw[GK_KB];
  f16 rdd[2];
  float rsx;
  int rsa; /* asum as loaded: converted at the store, so the fetch does not wait for its loads */
#define GK_FETCH_W(dst_, hdst_, kb0_)                                                                           \
  _Pragma("unroll") for (u32 k = 0; k < GK_KB; k++)                                                             \
    _Pragma("unroll") for (u32 i = 0; i < GK_WI; i++) {                                                         \
      dst_[k][i] = *(const G u32x4 *)(wp[i] + ((kb0_) + k) * 16u);                                              \
      hdst_[k][i] = kind == 5u ? hwp[i][(kb0_) + k] : 0u;                                                       \
    }
#define GK_FETCH_X(kb0_)                                                                                        \
  do {                                                                                                          \
    _Pragma("unroll") for (u32 i = 0; i < GK_T * 8u / NT; i++) rx[i] = *(const G u32x4 *)(xp[i] + (kb0_) * 32u); \
    _Pragma("unroll") for (u32 k = 0; k < GK_KB; k++) rsw[k] = swp[(kb0_) + k];                                 \
    if (ddp) rdd[0] = ddp[((kb0_) >> 3) * 2u], rdd[1] = ddp[((kb0_) >> 3) * 2u + 1u]; /* GK_KB divides 8: one super-block */ \
    rsa = t0 < GK_T * GK_KB ? sap[(kb0_)] : 0;                                                                 \
    rsx = t0 < GK_T * GK_KB ? sxp[(kb0_)] : 0.0f;                                                               \
  } while (0)
#define GK_STORE_X(bf_)                                                                                         \
  do {                                                                                                          \
    _Pragma("unroll") for (u32 i = 0; i < GK_T * 8u / NT; i++) {                                                \
      const u32 p = t0 + NT * i;                                                                                \
      *(LDSP u32x4 *)(gk_x[bf_] + (p >> 3) * GK_LS + (p & 7u) * 16u) = rx[i];                                   \
    }                                                                                                           \
    if (t0 < GK_R) {                                                                                            \
      hk4 mh_;                                                                                                  \
      _Pragma("unroll") for (u32 k = 0; k < GK_KB; k++) {                                                       \
        if (kind == 0u || kind == 8u) {                                                                         \
          const float df = (float)__builtin_bit_cast(f16, rsw[k]);                                              \
          gk_sw[bf_][k * GK_R + t0] = df;                                                                       \
          gk_mw[bf_][k * GK_R + t0] = kind == 0u ? -8.0f * df : 0.0f;                                           \
        } else {                                                                                                \
          gk_sw[bf_][k * GK_R + t0] = kind == 6u ? (float)rdd[0] * (float)((int)(rsw[k] & 63u) - 32)           \
                                                 : (float)rdd[0] * (float)(rsw[k] & 63u);                       \
          gk_mw[bf_][k * GK_R + t0] = kind == 6u ? 0.0f : -((float)rdd[1] * (float)(rsw[k] >> 8));             \
        }                                                                                                       \
      }                                                                                                         \
      (void)mh_;                                                                                                \
    }                                                                                                           \
    if (t0 < GK_T * GK_KB) kx_sa[bf_][t0] = (float)rsa * rsx;                                                  \
    if (t0 < GK_T * GK_KB) gk_sx[bf_][t0] = rsx;                                                                \
  } while (0)
  GK_FETCH_W(wa, ha, 0u);
  GK_FETCH_X(0u);
  GK_STORE_X(0u);
  barrier();
  u32 bf = 0;
#pragma unroll 1
  for (u32 kb0 = 0; kb0 < nb; kb0 += GK_KB) {
    const int more = kb0 + GK_KB < nb;
    if (more) { /* in flight during the math below */
      GK_FETCH_W(wn, hn, kb0 + GK_KB);
      GK_FETCH_X(kb0 + GK_KB);
    }
    const LDSP u8 *lx = gk_x[bf];
    const LDSP float *lsw = gk_sw[bf], *lsx = gk_sx[bf];
    const u32 nk = nb - kb0 < GK_KB ? nb - kb0 : GK_KB; /* = GK_KB; the branch keeps the blocks apart for the scheduler */
#pragma unroll
    for (u32 k = 0; k < GK_KB; k++) {
      if (k >= nk) break;
      u32x4 b[GK_WJ];
#pragma unroll
      for (u32 j = 0; j < GK_WJ; j++) b[j] = *(const LDSP u32x4 *)(lx + (16u * j + (l & 15u)) * GK_LS + k * 32u + 16u * h);
      const v8i zm = (v8i)(0x4B400000); /* see ie_gemm_q8 */
      float dx[GK_WJ];
#pragma unroll
      for (u32 j = 0; j < GK_WJ; j++) dx[j] = lsx[(16u * j + (l & 15u)) * GK_KB + k];
#pragma unroll
      for (u32 i = 0; i < GK_WI; i++) { /* one row tile at a time (fewer registers) */
        v8i c[GK_WJ];
        /* lane half h: weights 16 h .. 16 h + 15 = the low (h = 0) or high nibbles of the 16 bytes */
        u32x4 nb4 = h ? (wa[k][i] >> 4) & 0x0F0F0F0Fu : wa[k][i] & 0x0F0F0F0Fu;
        if (kind == 5u) { /* Q5_K: bit 4 of weights 16 h + 4 c .. + 3 */
          const u32 hb = ha[k][i] >> (16u * h);
          nb4.x |= ie_spread4(hb) << 4u, nb4.y |= ie_spread4(hb >> 4u) << 4u;
          nb4.z |= ie_spread4(hb >> 8u) << 4u, nb4.w |= ie_spread4(hb >> 12u) << 4u;
        } else if (kind == 6u || kind == 8u) { /* IQ4_XS / IQ4_NL: the int8 table values */
          nb4.x = ie_iq4_map(nb4.x), nb4.y = ie_iq4_map(nb4.y), nb4.z = ie_iq4_map(nb4.z), nb4.w = ie_iq4_map(nb4.w);
        }
        const v2i a0 = {(int)nb4.x, (int)nb4.y}, a1 = {(int)nb4.z, (int)nb4.w};
#pragma unroll
        for (u32 j = 0; j < GK_WJ; j++) {
          const v2i b0 = {(int)b[j].x, (int)b[j].y};
          c[j] = IE_WMMA_IU8(1, a0, 1, b0, zm, 0);
        }
#pragma unroll
        for (u32 j = 0; j < GK_WJ; j++) {
          const v2i b1 = {(int)b[j].z, (int)b[j].w};
          c[j] = IE_WMMA_IU8(1, a1, 1, b1, c[j], 0);
        }
        const f8 sw = *(const LDSP f8 *)(lsw + k * GK_R + wr + 16u * i + 8u * h);
#pragma unroll
        for (u32 j = 0; j < GK_WJ; j++) acc[i][j] += (sw * dx[j]) * (__builtin_bit_cast(f8, c[j]) - 12582912.0f); /* (da d sc) dq */
        if (kind != 6u && kind != 8u) { /* the min term in f32: - (dmin mn) (da asum) (fp16 overflows for large activations) */
          const f8 mw = *(const LDSP f8 *)(gk_mw[bf] + k * GK_R + wr + 16u * i + 8u * h);
#pragma unroll
          for (u32 j = 0; j < GK_WJ; j++) acc[i][j] += mw * kx_sa[bf][(16u * j + (l & 15u)) * GK_KB + k];
        }
      }
      __builtin_amdgcn_sched_barrier(0); /* keep the blocks apart: the scheduler otherwise overlaps them and spills */
    }
    if (more) GK_STORE_X(bf ^ 1u); /* nobody reads that buffer in this chunk */
    lbarrier();
    bf ^= 1u;
#pragma unroll
    for (u32 k = 0; k < GK_KB; k++)
#pragma unroll
      for (u32 i = 0; i < GK_WI; i++) wa[k][i] = wn[k][i], ha[k][i] = hn[k][i];
  }
#pragma unroll
  for (u32 i = 0; i < GK_WI; i++)
#pragma unroll
    for (u32 j = 0; j < GK_WJ; j++) {
      const u32 t = tbase + 16u * j + (l & 15u);
      if (t >= T) continue;
      const u32 pid = KX_PID(t);
      G float *yr = (G float *)(Y + (unsigned long)pid * ys);
      const G float *rr = res ? (const G float *)(res + (unsigned long)pid * rs) : 0;
      for (u32 v = 0; v < 8u; v++) {
        const u32 r = rbase + wr + 16u * i + 8u * h + v;
        if (r < rows) yr[r] = epilogue(acc[i][j][v], r, 0, rr);
      }
    }
  barrier(); /* the next token tile reuses the LDS buffers */
  }
#undef KX_PID
#undef GK_FETCH_W
#undef GK_FETCH_X
#undef GK_STORE_X
}

/* Q4_K x fp16 activations for prompt chunks (ie_gemm_q4k_h). The Q8
 * activations of the chunk first become fp16 (ie_q8_f16: q d, exact up to
 * the fp16 rounding); the weights are dequantized to fp16 in LDS (w = d sc q
 * - dmin m, once per weight and workgroup) and fp16 WMMA sums in f32 over
 * all of K: no per-block scale math on the sums (ie_gemm_q4kr: 3 VALU per
 * output element and block). Workgroup = 64 rows x 512 tokens, so a chunk
 * of up to 512 tokens reads each weight once; wave w: the 64 rows x tokens
 * 64 w .. + 63 (4 x 4 tiles of 16 x 16, 128 f32 registers). Per block of 32
 * (K step): the activations (512 x 32 fp16) and the dequantized weights
 * (64 x 32) to LDS, the next block's loads in registers during the math.
 * Rows % 64 == 0, nb % 8 == 0 (the host checks). Measured against
 * ie_gemm_q4kr (one harness with warm-up, tools/tilelang/ab_q4k.py, 512
 * tokens, without the prefetch): 34816 x 5120 1.982 vs 1.957 ms, 5120 x 17408
 * 1.269 vs 1.006, 10240 x 5120 0.661 vs 0.586; TileLang (same tile) 1.988,
 * 1.178, 0.610: not faster than int8, off by default (IE_GEMM_H=1). */
KERNEL ie_q8_f16(const G u8 *q, G f16 *xh, u32 nb, u32 qs, u32 hs) {
  q = TOKC(q, qs), xh = TOK(xh, hs);
  const u32 i = wgid() * NT + tid();
  if (i >= nb * 32u) return;
  const float d = ((const G float *)(q + 32u * nb))[i >> 5];
  xh[i] = (f16)((float)((const G i8 *)q)[i] * d);
}
#define QH_R 64u
#define QH_T 512u
#define QH_S 40u /* LDS row stride, halves (80 bytes: the 16 rows of a lane group hit distinct banks) */
static LDS f16 qh_x[QH_T * QH_S] __attribute__((aligned(16)));
static LDS f16 qh_w[QH_R * QH_S] __attribute__((aligned(16)));
typedef unsigned int u32x2v __attribute__((ext_vector_type(2)));
static inline __attribute__((always_inline)) void gemm_q4k_hx(const G u32 *qw, const G u16 *qs, const G f16 *xh, G float *y, u32 rows,
                                                            u32 nb, const G float *bias, const G float *res, u32 T, u32 hs, u32 ys,
                                                            u32 rs, const u32 QT, const int PF, const int BATCH) {
  const u32 WT = QT / 8u, NJ = WT / 16u, NL = QT * 4u / NT; /* tokens per wave, its token tiles, 16-byte loads per thread */
  const u32 ntt = (T + QT - 1u) / QT, tt = wgid() % ntt, rt = wgid() / ntt;
  const u32 r0 = rt * QH_R, t0 = tt * QT, w = __builtin_amdgcn_readfirstlane(tid() >> 5), l = lane();
  const u32 hl = l >> 4, rl = l & 15u, wt0 = t0 + WT * w;
  const int won = wt0 < T; /* wave-uniform: this wave has tokens */
  f8 acc[4][4]; /* [row tile][token tile < NJ] */
#pragma unroll
  for (u32 i = 0; i < 4u; i++)
#pragma unroll
    for (u32 j = 0; j < 4u; j++) acc[i][j] = (f8)(0.0f);
  /* loaders: activations, 16 bytes (8 halves) per chunk c = tid + 256 n: token c / 4, part c % 4 */
  const G f16 *xp[8];
#pragma unroll
  for (u32 n = 0; n < NL; n++) {
    const u32 c = tid() + NT * n, tk = t0 + (c >> 2);
    xp[n] = xh + (unsigned long)(tk < T ? tk : T - 1u) * hs + (c & 3u) * 8u;
  }
  /* weights: thread = row tid / 4, quarter q4 = tid % 4: weights 8 q4 .. + 7 of each block
   * (q4 < 2: low nibbles of bytes 8 q4 .. ; q4 >= 2: high nibbles of bytes 8 (q4 - 2) ..) */
  const u32 wr = tid() >> 2, q4 = tid() & 3u;
  const G u8 *wp = (const G u8 *)qw + (unsigned long)(r0 + wr) * nb * 16u + (q4 & 1u) * 8u;
  const G u16 *sp = qs + (unsigned long)(r0 + wr) * nb;
  const G f16 *dp = (const G f16 *)qs + (unsigned long)rows * nb + (unsigned long)(r0 + wr) * (nb >> 3) * 2u;
  u32x4 xr[8];
  u32x2v wb;
  u32 sm;
  float dd, dm;
#define QH_LOAD(kb_)                                                                            \
  do {                                                                                          \
    _Pragma("unroll") for (u32 n = 0; n < NL; n++) xr[n] = *(const G u32x4 *)(xp[n] + (kb_) * 32u); \
    wb = *(const G u32x2v *)(wp + (kb_) * 16u);                                                 \
    sm = sp[(kb_)];                                                                             \
    dd = (float)dp[((kb_) >> 3) * 2u], dm = (float)dp[((kb_) >> 3) * 2u + 1u];                  \
  } while (0)
  if (PF) QH_LOAD(0u);
#pragma unroll 1
  for (u32 kb = 0; kb < nb; kb++) {
    if (!PF) QH_LOAD(kb);
#pragma unroll
    for (u32 n = 0; n < NL; n++) {
      const u32 c = tid() + NT * n;
      *(LDSP u32x4 *)(qh_x + (c >> 2) * QH_S + (c & 3u) * 8u) = xr[n];
    }
    {
      const float a = dd * (float)(sm & 63u), mb = dm * (float)((sm >> 8) & 255u);
      hk8 wv;
#pragma unroll
      for (u32 e = 0; e < 8u; e++) {
        const u32 byte = ((e < 4u ? wb.x : wb.y) >> (8u * (e & 3u))) & 255u;
        const u32 qv = q4 >= 2u ? byte >> 4 : byte & 15u;
        wv[e] = (f16)(a * (float)qv - mb);
      }
      *(LDSP hk8 *)(qh_w + wr * QH_S + q4 * 8u) = wv;
    }
    barrier();
    if (PF && kb + 1u < nb) QH_LOAD(kb + 1u); /* in flight during the math */
    if (won && BATCH) { /* all fragments of a K half first, then its 16 WMMA */
#pragma unroll
      for (u32 kk = 0; kk < 2u; kk++) {
        hk8 a1[4], b1[4];
#pragma unroll
        for (u32 i = 0; i < 4u; i++) a1[i] = *(const LDSP hk8 *)(qh_w + (16u * i + rl) * QH_S + 16u * kk + 8u * hl);
#pragma unroll
        for (u32 j = 0; j < NJ; j++) b1[j] = *(const LDSP hk8 *)(qh_x + (WT * w + 16u * j + rl) * QH_S + 16u * kk + 8u * hl);
#pragma unroll
        for (u32 j = 0; j < NJ; j++)
#pragma unroll
          for (u32 i = 0; i < 4u; i++) acc[i][j] = IE_WMMA_F16(a1[i], b1[j], acc[i][j]);
      }
    } else if (won) {
      hk8 a[4][2];
#pragma unroll
      for (u32 i = 0; i < 4u; i++)
#pragma unroll
        for (u32 kk = 0; kk < 2u; kk++) a[i][kk] = *(const LDSP hk8 *)(qh_w + (16u * i + rl) * QH_S + 16u * kk + 8u * hl);
#pragma unroll
      for (u32 j = 0; j < NJ; j++) {
        hk8 bx[2];
#pragma unroll
        for (u32 kk = 0; kk < 2u; kk++) bx[kk] = *(const LDSP hk8 *)(qh_x + (WT * w + 16u * j + rl) * QH_S + 16u * kk + 8u * hl);
#pragma unroll
        for (u32 i = 0; i < 4u; i++)
#pragma unroll
          for (u32 kk = 0; kk < 2u; kk++) acc[i][j] = IE_WMMA_F16(a[i][kk], bx[kk], acc[i][j]);
      }
    }
    barrier();
  }
#undef QH_LOAD
  if (!won) return;
#pragma unroll
  for (u32 j = 0; j < NJ; j++) {
    const u32 t = wt0 + 16u * j + rl;
    if (t >= T) continue;
#pragma unroll
    for (u32 i = 0; i < 4u; i++)
#pragma unroll
      for (u32 v = 0; v < 8u; v++) {
        const u32 r = r0 + 16u * i + 8u * hl + v;
        y[(unsigned long)t * ys + r] = epilogue(acc[i][j][v], r, bias, res ? res + (unsigned long)t * rs : res);
      }
  }
}

/* PF = 0: the loads of a block at its start, not during the last block's
 * math. Measured (512 tokens, one harness with warm-up): 34816 x 5120 1.982
 * ms without vs 2.226 with the register prefetch; loading all fragments of a
 * K half before its WMMA (BATCH = 1) 2.154 ms. */
KERNEL ie_gemm_q4k_h(const G u32 *qw, const G u16 *qs, const G f16 *xh, G float *y, u32 rows, u32 nb,
                     const G float *bias, const G float *res, u32 T, u32 hs, u32 ys, u32 rs) {
  gemm_q4k_hx(qw, qs, xh, y, rows, nb, bias, res, T, hs, ys, rs, 512u, 0, 0);
}
KERNEL ie_gemm_q4k_h256(const G u32 *qw, const G u16 *qs, const G f16 *xh, G float *y, u32 rows, u32 nb,
                        const G float *bias, const G float *res, u32 T, u32 hs, u32 ys, u32 rs) {
  gemm_q4k_hx(qw, qs, xh, y, rows, nb, bias, res, T, hs, ys, rs, 256u, 0, 0);
}

/* ie_gemm_q4kr_sb: ie_gemm_q4kr for activations whose 8 blocks of a
 * super-block of 256 share one scale da (ie_requant_sb). Then the sum over
 * the blocks of a chunk is exact in int32: sum sc dq (sc: the 6-bit block
 * scales, dq <= 60960 in 24 bits, v_mad_i32_i24), and one float step per
 * chunk acc += (d da) sum: about 1.25 VALU per element and block instead of
 * 3. The min term as ie_gemm_q4kr. Measured (8K prefill, 2026-10-10): 5904
 * -> 5785 ms (2%), perplexity 4K 5.7357 -> 5.7354; off by default
 * (IE_Q4K_SB=1): the GEMM is also bound by its LDS loads and latency (without
 * any scale math it is only 16% faster). */
static LDS int gk_sc[2][GK_KB * GK_R] __attribute__((aligned(32)));
static LDS float gk_dd[2][GK_R] __attribute__((aligned(32)));
static inline v8i mul24v(v8i a, v8i b) { /* the operands fit in 24 bits (signed): v_mul_i32_i24 */
  return ((a << 8) >> 8) * ((b << 8) >> 8);
}
/* Requantize Q8 activations so that the 8 blocks of each super-block of 256
 * share one scale: dequantize (q d), then quantize with D = max |v| / 127
 * of the 256 values (as llama.cpp's Q8_K). One wave per super-block (lane
 * l: block l / 4, elements 8 (l % 4) ..), grid y = tokens. Same layout:
 * int8 [32 nb], float d [nb] (all D), u32 asum [nb]. nb % 8 == 0. */
KERNEL ie_requant_sb(const G u8 *qin, G u8 *qout, u32 nb, u32 is, u32 os) {
  qin = TOKC(qin, is), qout = TOK(qout, os);
  const u32 sb = wgid() * 8u + (tid() >> 5), l = lane();
  if (8u * sb >= nb) return; /* whole waves */
  const u32 blk = 8u * sb + (l >> 2), e0 = 8u * (l & 3u);
  const float d = ((const G float *)(qin + 32u * nb))[blk];
  const G i8 *src = (const G i8 *)qin + blk * 32u + e0;
  float v[8], m = 0.0f;
#pragma unroll
  for (u32 e = 0; e < 8u; e++) v[e] = (float)src[e] * d, m = __builtin_fmaxf(m, __builtin_fabsf(v[e]));
  m = wave_max_pos(m);
  const float D = m / 127.0f;
  G i8 *dst = (G i8 *)qout + blk * 32u + e0;
  float sum = 0.0f;
#pragma unroll
  for (u32 e = 0; e < 8u; e++) {
    const int q = D != 0.0f ? (int)__builtin_roundf(v[e] / D) : 0;
    dst[e] = (i8)q;
    sum += (float)q;
  }
  sum += shfl_xor_f(sum, 1u);
  sum += shfl_xor_f(sum, 2u);
  if ((l & 3u) == 0u) {
    ((G float *)(qout + 32u * nb))[blk] = D;
    ((G u32 *)(qout + 36u * nb))[blk] = (u32)(int)sum;
  }
}
KERNEL ie_gemm_q4kr_sb(const G u32 *qw, const G u16 *qs, const G u8 *xq, G float *y, u32 rows, u32 nb, const G float *bias,
                   const G float *res, u32 T, u32 xs, u32 ys, u32 rs) {
  /* nb % GK_KB == 0 (src/hip.c checks): no partial K chunk */
  const u32 ntt = (T + GK_T - 1u) / GK_T, tt = wgid() % ntt, rt = wgid() / ntt, t0 = tid(), w = t0 >> 5, l = lane();
  const u32 rbase = rt * GK_R, tbase = tt * GK_T, h = l >> 4, wr = 16u * GK_WI * w;
  f8 acc[GK_WI][GK_WJ];
  v8i acc_i[GK_WI][GK_WJ];
#pragma unroll
  for (u32 i = 0; i < GK_WI; i++)
#pragma unroll
    for (u32 j = 0; j < GK_WJ; j++) acc[i][j] = (f8)(0.0f), acc_i[i][j] = (v8i)(0);
  /* the addresses of chunk 0 (rows and tokens past the end are clamped:
   * computed, not stored); chunk kb0 adds kb0 * 32 bytes (scales: kb0) */
  const G u8 *wp[GK_WI];
#pragma unroll
  for (u32 i = 0; i < GK_WI; i++) {
    const u32 r = rbase + wr + 16u * i + (l & 15u);
    wp[i] = (const G u8 *)qw + (unsigned long)(r < rows ? r : rows - 1u) * nb * 16u; /* the whole 16-byte nibble block */
  }
  const G u8 *xp[GK_T * 8u / NT];
#pragma unroll
  for (u32 i = 0; i < GK_T * 8u / NT; i++) {
    const u32 p = t0 + NT * i, tk = p >> 3, gt = tbase + tk < T ? tbase + tk : T - 1u;
    xp[i] = xq + (unsigned long)gt * xs + (p & 7u) * 16u;
  }
  const u32 sr = rbase + t0 * 1u; /* scale rows of this thread: 1u consecutive (threads t0 * 1u < GK_R) */
  const u32 srr = sr < rows ? sr : rows - 1u; /* idle threads: a valid row */
  const G u16 *swp = qs + (unsigned long)srr * nb;
  const G f16 *ddp = (const G f16 *)qs + (unsigned long)rows * nb + (unsigned long)srr * (nb >> 3) * 2u;
  const u32 sxt = tbase + t0 / GK_KB;
  const G float *sxp = (const G float *)(xq + (unsigned long)(sxt < T ? sxt : T - 1u) * xs + 32u * nb) + t0 % GK_KB;
  const G int *sap = (const G int *)(xq + (unsigned long)(sxt < T ? sxt : T - 1u) * xs + 36u * nb) + t0 % GK_KB;
  u32x4 wa[GK_KB][GK_WI], wn[GK_KB][GK_WI]; /* weights: current chunk, next chunk */
  u32x4 rx[GK_T * 8u / NT];
  u16 rsw[GK_KB];
  f16 rdd[2];
  float rsx;
  int rsa; /* asum as loaded: converted at the store, so the fetch does not wait for its loads */
#define GK_FETCH_W(dst_, kb0_)                                                                                  \
  _Pragma("unroll") for (u32 k = 0; k < GK_KB; k++)                                                             \
    _Pragma("unroll") for (u32 i = 0; i < GK_WI; i++) dst_[k][i] = *(const G u32x4 *)(wp[i] + ((kb0_) + k) * 16u);
#define GK_FETCH_X(kb0_)                                                                                        \
  do {                                                                                                          \
    _Pragma("unroll") for (u32 i = 0; i < GK_T * 8u / NT; i++) rx[i] = *(const G u32x4 *)(xp[i] + (kb0_) * 32u); \
    _Pragma("unroll") for (u32 k = 0; k < GK_KB; k++) rsw[k] = swp[(kb0_) + k];                                 \
    rdd[0] = ddp[((kb0_) >> 3) * 2u], rdd[1] = ddp[((kb0_) >> 3) * 2u + 1u]; /* GK_KB divides 8: one super-block */ \
    rsa = t0 < GK_T * GK_KB ? sap[(kb0_)] : 0;                                                                 \
    rsx = t0 < GK_T * GK_KB ? sxp[(kb0_)] : 0.0f;                                                               \
  } while (0)
#define GK_STORE_X(bf_)                                                                                         \
  do {                                                                                                          \
    _Pragma("unroll") for (u32 i = 0; i < GK_T * 8u / NT; i++) {                                                \
      const u32 p = t0 + NT * i;                                                                                \
      *(LDSP u32x4 *)(gk_x[bf_] + (p >> 3) * GK_LS + (p & 7u) * 16u) = rx[i];                                   \
    }                                                                                                           \
    if (t0 < GK_R) {                                                                                            \
      hk4 mh_;                                                                                                  \
      _Pragma("unroll") for (u32 k = 0; k < GK_KB; k++) {                                                       \
        gk_sc[bf_][k * GK_R + t0] = (int)(rsw[k] & 63u);                                                        \
        mh_[k] = (f16)(-((float)rdd[1] * (float)(rsw[k] >> 8)));                                                \
      }                                                                                                         \
      gk_mh[bf_][t0] = mh_;                                                                                     \
      gk_dd[bf_][t0] = (float)rdd[0];                                                                           \
    }                                                                                                           \
    if (t0 < GK_T * GK_KB) ((LDSP f16 *)gk_sh[bf_])[t0] = (f16)((float)rsa * rsx);                                    \
    if (t0 < GK_T * GK_KB) gk_sx[bf_][t0] = rsx;                                                                \
  } while (0)
  GK_FETCH_W(wa, 0u);
  GK_FETCH_X(0u);
  GK_STORE_X(0u);
  barrier();
  u32 bf = 0;
#pragma unroll 1
  for (u32 kb0 = 0; kb0 < nb; kb0 += GK_KB) {
    const int more = kb0 + GK_KB < nb;
    if (more) { /* in flight during the math below */
      GK_FETCH_W(wn, kb0 + GK_KB);
      GK_FETCH_X(kb0 + GK_KB);
    }
    const LDSP u8 *lx = gk_x[bf];
    const LDSP float *lsx = gk_sx[bf];
    const LDSP int *lsc = gk_sc[bf];
    const u32 nk = nb - kb0 < GK_KB ? nb - kb0 : GK_KB; /* = GK_KB; the branch keeps the blocks apart for the scheduler */
#pragma unroll
    for (u32 k = 0; k < GK_KB; k++) {
      if (k >= nk) break;
      u32x4 b[GK_WJ];
#pragma unroll
      for (u32 j = 0; j < GK_WJ; j++) b[j] = *(const LDSP u32x4 *)(lx + (16u * j + (l & 15u)) * GK_LS + k * 32u + 16u * h);
      const v8i zm = (v8i)(0);
#pragma unroll
      for (u32 i = 0; i < GK_WI; i++) { /* one row tile at a time (fewer registers) */
        v8i c[GK_WJ];
        /* lane half h: weights 16 h .. 16 h + 15 = the low (h = 0) or high nibbles of the 16 bytes */
        const u32x4 nb4 = h ? (wa[k][i] >> 4) & 0x0F0F0F0Fu : wa[k][i] & 0x0F0F0F0Fu;
        const v2i a0 = {(int)nb4.x, (int)nb4.y}, a1 = {(int)nb4.z, (int)nb4.w};
#pragma unroll
        for (u32 j = 0; j < GK_WJ; j++) {
          const v2i b0 = {(int)b[j].x, (int)b[j].y};
          c[j] = IE_WMMA_IU8(1, a0, 1, b0, zm, 0);
        }
#pragma unroll
        for (u32 j = 0; j < GK_WJ; j++) {
          const v2i b1 = {(int)b[j].z, (int)b[j].w};
          c[j] = IE_WMMA_IU8(1, a1, 1, b1, c[j], 0);
        }
        const v8i scv = *(const LDSP v8i *)(lsc + k * GK_R + wr + 16u * i + 8u * h);
#pragma unroll
        for (u32 j = 0; j < GK_WJ; j++) acc_i[i][j] += mul24v(c[j], scv); /* sc dq, exact */
      }
    }
#pragma unroll
    for (u32 i = 0; i < GK_WI; i++) { /* the chunk's scale: d of the rows x the shared da of the tokens */
      const f8 dd = *(const LDSP f8 *)(gk_dd[bf] + wr + 16u * i + 8u * h);
#pragma unroll
      for (u32 j = 0; j < GK_WJ; j++) {
        const float dx0 = lsx[(16u * j + (l & 15u)) * GK_KB];
        acc[i][j] += (dd * dx0) * __builtin_convertvector(acc_i[i][j], f8);
        acc_i[i][j] = (v8i)(0);
      }
    }
    { /* the min term of the chunk: lane half 0 holds K = blocks 0 .. GK_KB - 1, half 1 zeros */
      const hk4 z4 = (hk4)(0.0f);
      hk8 bm[GK_WJ];
#pragma unroll
      for (u32 j = 0; j < GK_WJ; j++) {
        const hk4 v = h ? z4 : gk_sh[bf][16u * j + (l & 15u)];
        bm[j] = (hk8){v[0], v[1], v[2], v[3], 0, 0, 0, 0};
      }
#pragma unroll
      for (u32 i = 0; i < GK_WI; i++) {
        const hk4 v = h ? z4 : gk_mh[bf][wr + 16u * i + (l & 15u)];
        const hk8 am = {v[0], v[1], v[2], v[3], 0, 0, 0, 0};
#pragma unroll
        for (u32 j = 0; j < GK_WJ; j++) acc[i][j] = IE_WMMA_F16(am, bm[j], acc[i][j]);
      }
    }
    if (more) GK_STORE_X(bf ^ 1u); /* nobody reads that buffer in this chunk */
    lbarrier();
    bf ^= 1u;
#pragma unroll
    for (u32 k = 0; k < GK_KB; k++)
#pragma unroll
      for (u32 i = 0; i < GK_WI; i++) wa[k][i] = wn[k][i];
  }
#pragma unroll
  for (u32 i = 0; i < GK_WI; i++)
#pragma unroll
    for (u32 j = 0; j < GK_WJ; j++) {
      const u32 t = tbase + 16u * j + (l & 15u);
      if (t >= T) continue;
      for (u32 v = 0; v < 8u; v++) {
        const u32 r = rbase + wr + 16u * i + 8u * h + v;
        if (r < rows) y[t * ys + r] = epilogue(acc[i][j][v], r, bias, res ? res + t * rs : res);
      }
    }
#undef GK_FETCH_W
#undef GK_FETCH_X
#undef GK_STORE_X
}

/* ie_gemm_q6kr: ie_gemm_q4kr for MAT_Q6K weights. A operands: the q - 32
 * bytes (ie_q6k_sw), in the standard K order so that each WMMA covers one
 * half (one int8 scale): c0 = sum over weights 0..15, c1 = over 16..31;
 * then acc += da ((d sc0) c0 + (d sc1) c1). */
#ifndef G6_PAD
#define G6_PAD 16u /* bytes after each token row of the activation tile in LDS */
#endif
#define G6_LS (GK_KB * 32u + G6_PAD)
static LDS u8 g6_x[2][GK_T * G6_LS] __attribute__((aligned(16)));
typedef unsigned int u32x2 __attribute__((ext_vector_type(2)));
KERNEL ie_gemm_q6kr(const G u32 *qw, const G u16 *qs, const G u8 *xq, G float *y, u32 rows, u32 nb, const G float *bias,
                   const G float *res, u32 T, u32 xs, u32 ys, u32 rs) {
  /* nb % GK_KB == 0 (src/hip.c checks): no partial K chunk */
  const u32 ntt = (T + GK_T - 1u) / GK_T, tt = wgid() % ntt, rt = wgid() / ntt, t0 = tid(), w = t0 >> 5, l = lane();
  const u32 rbase = rt * GK_R, tbase = tt * GK_T, h = l >> 4, wr = 16u * GK_WI * w;
  f8 acc[GK_WI][GK_WJ];
#pragma unroll
  for (u32 i = 0; i < GK_WI; i++)
#pragma unroll
    for (u32 j = 0; j < GK_WJ; j++) acc[i][j] = (f8)(0.0f);
  /* the addresses of chunk 0 (rows and tokens past the end are clamped:
   * computed, not stored); chunk kb0 adds kb0 * 32 bytes (scales: kb0) */
  const G u8 *wp[GK_WI];
  const G u32 *hp[GK_WI];
#pragma unroll
  for (u32 i = 0; i < GK_WI; i++) {
    const u32 r = rbase + wr + 16u * i + (l & 15u), rc = r < rows ? r : rows - 1u;
    wp[i] = (const G u8 *)qw + (unsigned long)rc * nb * 16u; /* the 16-byte nibble block */
    hp[i] = qw + ie_q6k_hw(rows, rc, 0u, 0u, nb);             /* the 2 high-bits words */
  }
  const G u8 *xp[GK_T * 8u / NT];
#pragma unroll
  for (u32 i = 0; i < GK_T * 8u / NT; i++) {
    const u32 p = t0 + NT * i, tk = p >> 3, gt = tbase + tk < T ? tbase + tk : T - 1u;
    xp[i] = xq + (unsigned long)gt * xs + (p & 7u) * 16u;
  }
  const u32 sr = rbase + t0 * 1u; /* scale rows of this thread: 1u consecutive (threads t0 * 1u < GK_R) */
  const u32 srr = sr < rows ? sr : rows - 1u; /* idle threads: a valid row */
  const G u16 *swp = qs + ie_q6k_sc(srr, 0u, nb);
  const G f16 *ddp = (const G f16 *)qs + ie_q6k_d(rows, srr, 0u, nb);
  const u32 sxt = tbase + t0 / GK_KB;
  const G float *sxp = (const G float *)(xq + (unsigned long)(sxt < T ? sxt : T - 1u) * xs + 32u * nb) + t0 % GK_KB;
  u32x4 wa[GK_KB][GK_WI], wn[GK_KB][GK_WI]; /* weights: current chunk, next chunk */
  u32x2 ha[GK_KB][GK_WI], hn[GK_KB][GK_WI]; /* their high bits */
  u32x4 rx[GK_T * 8u / NT];
  u16 rsw[GK_KB];
  f16 rdd;
  float rsx;
#define GK_FETCH_W(dst_, kb0_)                                                                                  \
  _Pragma("unroll") for (u32 k = 0; k < GK_KB; k++)                                                             \
    _Pragma("unroll") for (u32 i = 0; i < GK_WI; i++) {                                                        \
      dst_[k][i] = *(const G u32x4 *)(wp[i] + ((kb0_) + k) * 16u);                                              \
      GK_H(dst_)[k][i] = *(const G u32x2 *)(hp[i] + ((kb0_) + k) * 2u);                                            \
    }
#define GK_FETCH_X(kb0_)                                                                                        \
  do {                                                                                                          \
    _Pragma("unroll") for (u32 i = 0; i < GK_T * 8u / NT; i++) rx[i] = *(const G u32x4 *)(xp[i] + (kb0_) * 32u); \
    _Pragma("unroll") for (u32 k = 0; k < GK_KB; k++) rsw[k] = swp[(kb0_) + k];                                 \
    rdd = ddp[(kb0_) >> 3]; /* GK_KB divides 8: one super-block */                                            \
    rsx = t0 < GK_T * GK_KB ? sxp[(kb0_)] : 0.0f;                                                               \
  } while (0)
#define GK_STORE_X(bf_)                                                                                         \
  do {                                                                                                          \
    _Pragma("unroll") for (u32 i = 0; i < GK_T * 8u / NT; i++) {                                                \
      const u32 p = t0 + NT * i;                                                                                \
      *(LDSP u32x4 *)(g6_x[bf_] + (p >> 3) * G6_LS + (p & 7u) * 16u) = rx[i];                                   \
    }                                                                                                           \
    if (t0 < GK_R) _Pragma("unroll") for (u32 k = 0; k < GK_KB; k++) {                                       \
      gk_sw[bf_][k * GK_R + t0] = (float)rdd * (float)(int)(signed char)(rsw[k] & 255u); /* d sc0 */           \
      gk_mw[bf_][k * GK_R + t0] = (float)rdd * (float)(int)(signed char)(rsw[k] >> 8);   /* d sc1 */           \
    }                                                                                                           \
    if (t0 < GK_T * GK_KB) gk_sx[bf_][t0] = rsx;                                                                \
  } while (0)
#define GK_H(d_) GK_H_##d_
#define GK_H_wa ha
#define GK_H_wn hn
  GK_FETCH_W(wa, 0u);
  GK_FETCH_X(0u);
  GK_STORE_X(0u);
  barrier();
  u32 bf = 0;
#pragma unroll 1
  for (u32 kb0 = 0; kb0 < nb; kb0 += GK_KB) {
    const int more = kb0 + GK_KB < nb;
    if (more) { /* in flight during the math below */
      GK_FETCH_W(wn, kb0 + GK_KB);
      GK_FETCH_X(kb0 + GK_KB);
    }
    const LDSP u8 *lx = g6_x[bf];
    const LDSP float *lsw = gk_sw[bf], *lsx = gk_sx[bf], *lmw = gk_mw[bf];
    const u32 nk = nb - kb0 < GK_KB ? nb - kb0 : GK_KB; /* = GK_KB; the branch keeps the blocks apart for the scheduler */
#pragma unroll
    for (u32 k = 0; k < GK_KB; k++) {
      if (k >= nk) break;
      /* the standard K order: WMMA 1 = weights 0..15 (half 0), lane half h
       * bytes 8h .. 8h + 7; WMMA 2 = weights 16..31 (half 1), bytes 16 + 8h .. */
      v2i b0[GK_WJ], b1[GK_WJ];
#pragma unroll
      for (u32 j = 0; j < GK_WJ; j++) {
        const LDSP u8 *pb = lx + (16u * j + (l & 15u)) * G6_LS + k * 32u + 8u * h;
        b0[j] = *(const LDSP v2i *)pb, b1[j] = *(const LDSP v2i *)(pb + 16u);
      }
      const v8i zm = (v8i)(0x4B400000); /* see ie_gemm_q8 */
      float dx[GK_WJ];
#pragma unroll
      for (u32 j = 0; j < GK_WJ; j++) dx[j] = lsx[(16u * j + (l & 15u)) * GK_KB + k];
#pragma unroll
      for (u32 i = 0; i < GK_WI; i++) { /* one row tile at a time (fewer registers) */
        v8i c0[GK_WJ], c1[GK_WJ];
        /* lane half h: the q - 32 bytes (ie_q6k_sw) of words 2h, 2h + 1 of each half */
        const u32 wk[4] = {wa[k][i].x, wa[k][i].y, wa[k][i].z, wa[k][i].w};
        const v2i a0 = {(int)ie_q6k_sw(wk[2u * h], ha[k][i].x, 0u, 2u * h), (int)ie_q6k_sw(wk[2u * h + 1u], ha[k][i].x, 0u, 2u * h + 1u)};
        const v2i a1 = {(int)ie_q6k_sw(wk[2u * h], ha[k][i].y, 1u, 2u * h), (int)ie_q6k_sw(wk[2u * h + 1u], ha[k][i].y, 1u, 2u * h + 1u)};
#pragma unroll
        for (u32 j = 0; j < GK_WJ; j++) c0[j] = IE_WMMA_IU8(1, a0, 1, b0[j], zm, 0);
#pragma unroll
        for (u32 j = 0; j < GK_WJ; j++) c1[j] = IE_WMMA_IU8(1, a1, 1, b1[j], zm, 0);
        const f8 s0 = *(const LDSP f8 *)(lsw + k * GK_R + wr + 16u * i + 8u * h);
        const f8 s1 = *(const LDSP f8 *)(lmw + k * GK_R + wr + 16u * i + 8u * h);
#pragma unroll
        for (u32 j = 0; j < GK_WJ; j++) { /* da ((d sc0) d0 + (d sc1) d1) */
          f8 in = s0 * (__builtin_bit_cast(f8, c0[j]) - 12582912.0f);
          in += s1 * (__builtin_bit_cast(f8, c1[j]) - 12582912.0f);
          acc[i][j] += dx[j] * in;
        }
      }
      __builtin_amdgcn_sched_barrier(0); /* keep the blocks apart: the scheduler otherwise overlaps them and spills */
    }
    if (more) GK_STORE_X(bf ^ 1u); /* nobody reads that buffer in this chunk */
    lbarrier();
    bf ^= 1u;
#pragma unroll
    for (u32 k = 0; k < GK_KB; k++)
#pragma unroll
      for (u32 i = 0; i < GK_WI; i++) wa[k][i] = wn[k][i], ha[k][i] = hn[k][i];
  }
#pragma unroll
  for (u32 i = 0; i < GK_WI; i++)
#pragma unroll
    for (u32 j = 0; j < GK_WJ; j++) {
      const u32 t = tbase + 16u * j + (l & 15u);
      if (t >= T) continue;
      for (u32 v = 0; v < 8u; v++) {
        const u32 r = rbase + wr + 16u * i + 8u * h + v;
        if (r < rows) y[t * ys + r] = epilogue(acc[i][j][v], r, bias, res ? res + t * rs : res);
      }
    }
#undef GK_FETCH_W
#undef GK_FETCH_X
#undef GK_STORE_X
#undef GK_H
#undef GK_H_wa
#undef GK_H_wn
}

/* The same product with fp16 WMMA (v_wmma_f32_16x16x16_f16, f32 sums):
 * while staging the tiles in LDS, each weight becomes fp16 (int8 x its
 * block scale) and each activation too (int8 x its block scale), so the
 * WMMA sums need no per-block scaling. Tile: 128 rows x 64 tokens, K in
 * chunks of GH_K = 64; waves as in ie_gemm_q8. Lane layout as the int8
 * WMMA (8 values per lane). fp16 keeps 11 significant bits: each product
 * is rounded once to fp16 (relative error <= 2^-11) before the f32 sums. */
typedef _Float16 h8 __attribute__((ext_vector_type(8)));
typedef float v8f __attribute__((ext_vector_type(8)));
#define GH_K 64u
#define GH_LS (GH_K + 8u) /* LDS row stride in halves (16-byte aligned rows, fewer bank conflicts) */
static LDS f16 gh_w[GM_R * GH_LS];
static LDS f16 gh_x[GM_T * GH_LS];
KERNEL ie_gemm_h(const G u32 *qw, const G f16 *qs, const G u8 *xq, G float *y, u32 rows, u32 nb, const G float *bias,
                 const G float *res, u32 T, u32 xs, u32 ys, u32 rs) {
  const u32 ntt = (T + GM_T - 1u) / GM_T, tt = wgid() % ntt, rt = wgid() / ntt, t0 = tid(), w = t0 >> 5, l = lane();
  const u32 rbase = rt * GM_R, tbase = tt * GM_T, h = l >> 4;
  const u32 wr = 32u * (w & 3u), wt = 32u * (w >> 2);
  const u32 K = nb * 32u;
  v8f acc[2][2];
  for (u32 i = 0; i < 2u; i++)
    for (u32 j = 0; j < 2u; j++) acc[i][j] = (v8f)(0.0f);
  for (u32 k0 = 0; k0 < K; k0 += GH_K) { /* K is a multiple of 32; a last chunk of 32 is padded with zeros */
    /* weights: 128 rows x 4 pieces of 16 int8 (one piece: half a block) */
    for (u32 p = t0; p < GM_R * 4u; p += NT) {
      const u32 r = p >> 2, pc = p & 3u, gr = rbase + r < rows ? rbase + r : rows - 1u, kk = k0 + pc * 16u;
      h8 lo = (h8)(0.0f), hi = (h8)(0.0f);
      if (kk < K) {
        const u32x4 q = *(const G u32x4 *)(qw + ie_q8_dst_word(gr, kk >> 5, (kk & 31u) >> 2, nb));
        const float sc = (float)qs[ie_q8_dst_scale(gr, kk >> 5, nb)];
        const u32 wd[4] = {q.x, q.y, q.z, q.w};
        for (u32 e = 0; e < 8u; e++) lo[e] = (f16)(sc * (float)(i8)ie_byte(wd[e >> 2], e & 3u));
        for (u32 e = 0; e < 8u; e++) hi[e] = (f16)(sc * (float)(i8)ie_byte(wd[2u + (e >> 2)], e & 3u));
      }
      *(LDSP h8 *)(gh_w + r * GH_LS + pc * 16u) = lo;
      *(LDSP h8 *)(gh_w + r * GH_LS + pc * 16u + 8u) = hi;
    }
    /* activations: 64 tokens x 4 pieces */
    for (u32 p = t0; p < GM_T * 4u; p += NT) {
      const u32 tk = p >> 2, pc = p & 3u, gt = tbase + tk < T ? tbase + tk : T - 1u, kk = k0 + pc * 16u;
      h8 lo = (h8)(0.0f), hi = (h8)(0.0f);
      if (kk < K) {
        const G u8 *xt = xq + (unsigned long)gt * xs;
        const u32x4 q = *(const G u32x4 *)(xt + kk);
        const float sc = ((const G float *)(xt + 32u * nb))[kk >> 5];
        const u32 wd[4] = {q.x, q.y, q.z, q.w};
        for (u32 e = 0; e < 8u; e++) lo[e] = (f16)(sc * (float)(i8)ie_byte(wd[e >> 2], e & 3u));
        for (u32 e = 0; e < 8u; e++) hi[e] = (f16)(sc * (float)(i8)ie_byte(wd[2u + (e >> 2)], e & 3u));
      }
      *(LDSP h8 *)(gh_x + tk * GH_LS + pc * 16u) = lo;
      *(LDSP h8 *)(gh_x + tk * GH_LS + pc * 16u + 8u) = hi;
    }
    lbarrier();
    for (u32 ks = 0; ks < GH_K; ks += 16u) {
      h8 a[2], bb[2];
      for (u32 i = 0; i < 2u; i++) {
        a[i] = *(const LDSP h8 *)(gh_w + (wr + 16u * i + (l & 15u)) * GH_LS + ks + 8u * h);
        bb[i] = *(const LDSP h8 *)(gh_x + (wt + 16u * i + (l & 15u)) * GH_LS + ks + 8u * h);
      }
      for (u32 i = 0; i < 2u; i++)
        for (u32 j = 0; j < 2u; j++) acc[i][j] = IE_WMMA_F16(a[i], bb[j], acc[i][j]);
    }
    lbarrier();
  }
  for (u32 i = 0; i < 2u; i++)
    for (u32 j = 0; j < 2u; j++) {
      const u32 t = tbase + wt + 16u * j + (l & 15u);
      if (t >= T) continue;
      for (u32 v = 0; v < 8u; v++) {
        const u32 r = rbase + wr + 16u * i + 8u * h + v;
        if (r < rows) y[t * ys + r] = epilogue(acc[i][j][v], r, bias, res ? res + t * rs : res);
      }
    }
}

/* y = W x for an f32 matrix (F16 weights dequantized at load):
 * the same grid; lane l does the elements ie_lane_blk(l, t) < cols. */
/* One row per workgroup (small matrices, e.g. 48 x 5120: latency bound;
 * one row per wave gave 6 workgroups, 20 dependent load rounds each).
 * Thread t takes columns t, t + 256, ..., 8 loads of each in flight; then
 * the wave tree and the workgroup sum (wg_sum: waves 0..7 in order). */
static inline float gemv_f32_row(const G float *row, const G float *x, u32 cols) {
  float acc = 0.0f;
  u32 c = tid();
  for (; c + 7u * NT < cols; c += 8u * NT) {
    float wv[8], xv[8];
#pragma unroll
    for (u32 k = 0; k < 8u; k++) wv[k] = row[c + k * NT], xv[k] = x[c + k * NT];
#pragma unroll
    for (u32 k = 0; k < 8u; k++) acc += wv[k] * xv[k];
  }
  for (; c < cols; c += NT) acc += row[c] * x[c];
  return wg_sum(acc);
}
KERNEL ie_gemv_f32(const G float *w, const G float *x, G float *y, u32 rows, u32 cols, const G float *bias,
                   const G float *res, const G float *nw, G float *ny, G u8 *nq, float eps, G u32 *count) {
  const u32 r = wgid();
  if (r < rows) {
    const float acc = gemv_f32_row(w + (unsigned long)r * cols, x, cols);
    if (tid() == 0u) y[r] = epilogue(acc, r, bias, res);
  }
  if (nw) gemv_norm_tail(y, rows, nw, ny, nq, eps, count);
}

/* ie_gemv_f32 for T tokens in one launch (grid y = token; byte strides xs,
 * ys, rs between tokens): the same arithmetic per token. */
KERNEL ie_gemv_f32_t(const G float *w, const G float *x, G float *y, u32 rows, u32 cols, const G float *bias,
                     const G float *res, u32 xs, u32 ys, u32 rs) {
  x = TOKC(x, xs), y = TOK(y, ys), res = TOK(res, rs);
  const u32 r = wgid();
  if (r >= rows) return;
  const float acc = gemv_f32_row(w + (unsigned long)r * cols, x, cols);
  if (tid() == 0u) y[r] = epilogue(acc, r, bias, res);
}

/* ie_gemv_f32_t for prompt chunks (many tokens, not bitwise equal to
 * ie_gemv_f32): one row per wave, 8 rows per workgroup. */
KERNEL ie_gemv_f32_tw(const G float *w, const G float *x, G float *y, u32 rows, u32 cols, const G float *bias,
                      const G float *res, u32 xs, u32 ys, u32 rs) {
  x = TOKC(x, xs), y = TOK(y, ys), res = TOK(res, rs);
  const u32 r = ie_gemv_row(wgid(), tid() >> 5), l = lane();
  if (r >= rows) return;
  const G float *row = w + (unsigned long)r * cols;
  float acc = 0.0f;
  u32 t = 0;
  for (; ie_lane_blk(l, t + 7u) < cols; t += 8u) {
    float wv[8], xv[8];
#pragma unroll
    for (u32 k = 0; k < 8u; k++) wv[k] = row[ie_lane_blk(l, t + k)], xv[k] = x[ie_lane_blk(l, t + k)];
#pragma unroll
    for (u32 k = 0; k < 8u; k++) acc += wv[k] * xv[k];
  }
  for (; ie_lane_blk(l, t) < cols; t++) acc += row[ie_lane_blk(l, t)] * x[ie_lane_blk(l, t)];
  acc = wave_tree_f(acc);
  if (l == 0u) y[r] = epilogue(acc, r, bias, res);
}

/* f32 matrix x prompt chunk, for small matrices (the 96 x 5120 projections
 * of qwen35, Qwen4's 256 x 2048 router): workgroup (g, tt) = rows 8 GS_R g ..
 * (GS_R per wave) and tokens GS_T tt ... Per chunk of 256 columns the tokens'
 * x go to LDS once for the 8 waves; lane l takes the columns l, l + 32, .. of
 * its rows, each weight used for the GS_T tokens and each x for the GS_R rows.
 * Then a wave sum per token and row. Not bitwise equal to ie_gemv_f32. */
#ifndef GS_T
#define GS_T 8u
#endif
#define GS_C 256u
#ifndef GS_R
#define GS_R 2u /* rows per wave: src/hip.c IE_GS_R */
#endif
static LDS float gs_x[2][GS_T][GS_C];
KERNEL ie_gemm_f32_s(const G float *w, const G float *x, G float *y, u32 rows, u32 cols, const G float *bias,
                     const G float *res, u32 xs, u32 ys, u32 rs, u32 T) {
  const u32 ntt = (T + GS_T - 1u) / GS_T, tt = wgid() % ntt, g = wgid() / ntt, wv = tid() >> 5, l = lane();
  const u32 r0 = GS_R * (8u * g + wv), t0 = GS_T * tt;
  const G float *row[GS_R];
#pragma unroll
  for (u32 i = 0; i < GS_R; i++) row[i] = w + (unsigned long)(r0 + i < rows ? r0 + i : rows - 1u) * cols;
  float acc[GS_R][GS_T];
#pragma unroll
  for (u32 i = 0; i < GS_R; i++)
#pragma unroll
    for (u32 t = 0; t < GS_T; t++) acc[i][t] = 0.0f;
  /* chunk q's x (GS_T tokens x 256 columns) in gs_x[q & 1]; chunk q + 1's loads are in flight during q's FMAs */
  float xr[GS_T * GS_C / NT];
#define GS_LOAD(c0)                                                                                                  \
  _Pragma("unroll") for (u32 n = 0; n < GS_T * GS_C / NT; n++) {                                                     \
    const u32 i = tid() + NT * n, t = i / GS_C, c = i % GS_C, tk = t0 + t < T ? t0 + t : T - 1u;                     \
    xr[n] = (c0) + c < cols ? ((const G float *)((const G u8 *)x + (unsigned long)tk * xs))[(c0) + c] : 0.0f;       \
  }
#define GS_STORE(bf)                                                                                                 \
  _Pragma("unroll") for (u32 n = 0; n < GS_T * GS_C / NT; n++) {                                                     \
    const u32 i = tid() + NT * n;                                                                                    \
    gs_x[bf][i / GS_C][i % GS_C] = xr[n];                                                                            \
  }
  GS_LOAD(0u)
  GS_STORE(0u)
  lbarrier();
  for (u32 c0 = 0, q = 0; c0 < cols; c0 += GS_C, q ^= 1u) {
    const u32 nc = cols - c0 < GS_C ? cols - c0 : GS_C;
    const int more = c0 + GS_C < cols;
    if (more) GS_LOAD(c0 + GS_C)
#pragma unroll
    for (u32 k = 0; k < GS_C / 32u; k++) {
      const u32 c = l + 32u * k;
      float wk[GS_R];
#pragma unroll
      for (u32 i = 0; i < GS_R; i++) wk[i] = c < nc ? row[i][c0 + c] : 0.0f;
#pragma unroll
      for (u32 t = 0; t < GS_T; t++) {
        const float xv = gs_x[q][t][c];
#pragma unroll
        for (u32 i = 0; i < GS_R; i++) acc[i][t] += wk[i] * xv;
      }
    }
    if (more) GS_STORE(q ^ 1u) /* gs_x[q ^ 1] was last read before the previous barrier */
    lbarrier();
  }
#undef GS_LOAD
#undef GS_STORE
#pragma unroll
  for (u32 i = 0; i < GS_R; i++)
#pragma unroll
    for (u32 t = 0; t < GS_T; t++) {
      const float a = wave_tree_f(acc[i][t]);
      const u32 tk = t0 + t, r = r0 + i;
      if (l == 0u && r < rows && tk < T)
        ((G float *)((G u8 *)y + (unsigned long)tk * ys))[r] = epilogue(a, r, bias, res ? (const G float *)((const G u8 *)res + (unsigned long)tk * rs) : res);
    }
}


/* 64x64 register-tiled double-buffered FP32 GEMM for prompt chunks (T >= 256, cols % 4 == 0, xs % 16 == 0).
 * Grid ((rows + 63) / 64, (T + 63) / 64), block 256 (16x16 threads, each computing 4 tokens x 4 rows). */
static LDS float gt64_w[2][16u][68u] __attribute__((aligned(16)));
static LDS float gt64_x[2][16u][68u] __attribute__((aligned(16)));
KERNEL ie_gemm_f32_t64(const G float *w, const G float *x, G float *y, u32 rows, u32 cols, const G float *bias,
                       const G float *res, u32 xs, u32 ys, u32 rs, u32 T) {
  const u32 r0 = wgid() * 64u, t0 = tokid() * 64u;
  if (r0 >= rows || t0 >= T) return;
  const u32 t = tid(), tx = t & 15u, ty = t >> 4;
  const u32 lr = t >> 2, lc = (t & 3u) << 2;
  const u32 gr = r0 + lr < rows ? r0 + lr : rows - 1u;
  const u32 gt = t0 + lr < T ? t0 + lr : T - 1u;
  const G float *wrow = w + (unsigned long)gr * cols;
  const G float *xrow = (const G float *)((const G u8 *)x + (unsigned long)gt * xs);

  f32x4 rw = lc < cols ? *(const G f32x4 *)(wrow + lc) : (f32x4)(0.0f);
  f32x4 rx = lc < cols ? *(const G f32x4 *)(xrow + lc) : (f32x4)(0.0f);
  gt64_w[0][lc + 0u][lr] = rw.x;
  gt64_w[0][lc + 1u][lr] = rw.y;
  gt64_w[0][lc + 2u][lr] = rw.z;
  gt64_w[0][lc + 3u][lr] = rw.w;
  gt64_x[0][lc + 0u][lr] = rx.x;
  gt64_x[0][lc + 1u][lr] = rx.y;
  gt64_x[0][lc + 2u][lr] = rx.z;
  gt64_x[0][lc + 3u][lr] = rx.w;
  lbarrier();

  f32x4 acc0 = (f32x4)(0.0f), acc1 = (f32x4)(0.0f), acc2 = (f32x4)(0.0f), acc3 = (f32x4)(0.0f);
  u32 bf = 0u;
  for (u32 c0 = 0u; c0 < cols; c0 += 16u) {
    const int more = c0 + 16u < cols;
    f32x4 rwn = (f32x4)(0.0f), rxn = (f32x4)(0.0f);
    if (more) {
      const u32 nc = c0 + 16u + lc;
      rwn = nc < cols ? *(const G f32x4 *)(wrow + nc) : (f32x4)(0.0f);
      rxn = nc < cols ? *(const G f32x4 *)(xrow + nc) : (f32x4)(0.0f);
    }
#pragma unroll 4
    for (u32 k = 0u; k < 16u; k++) {
      const f32x4 wv = *(const LDSP f32x4 *)(&gt64_w[bf][k][tx * 4u]);
      const f32x4 xv = *(const LDSP f32x4 *)(&gt64_x[bf][k][ty * 4u]);
      acc0 += wv * xv.x;
      acc1 += wv * xv.y;
      acc2 += wv * xv.z;
      acc3 += wv * xv.w;
    }
    if (more) {
      const u32 nb = bf ^ 1u;
      gt64_w[nb][lc + 0u][lr] = rwn.x;
      gt64_w[nb][lc + 1u][lr] = rwn.y;
      gt64_w[nb][lc + 2u][lr] = rwn.z;
      gt64_w[nb][lc + 3u][lr] = rwn.w;
      gt64_x[nb][lc + 0u][lr] = rxn.x;
      gt64_x[nb][lc + 1u][lr] = rxn.y;
      gt64_x[nb][lc + 2u][lr] = rxn.z;
      gt64_x[nb][lc + 3u][lr] = rxn.w;
    }
    lbarrier();
    bf ^= 1u;
  }

  const f32x4 av[4] = {acc0, acc1, acc2, acc3};
#pragma unroll
  for (u32 it = 0u; it < 4u; it++) {
    const u32 tk = t0 + ty * 4u + it;
    if (tk >= T) break;
    G float *yp = (G float *)((G u8 *)y + (unsigned long)tk * ys);
    const G float *rp = res ? (const G float *)((const G u8 *)res + (unsigned long)tk * rs) : 0;
    const float vals[4] = {av[it].x, av[it].y, av[it].z, av[it].w};
#pragma unroll
    for (u32 ir = 0u; ir < 4u; ir++) {
      const u32 r = r0 + tx * 4u + ir;
      if (r < rows) yp[r] = epilogue(vals[ir], r, bias, rp);
    }
  }
}


#if defined(__GFX11__)
/* BF16 WMMA F32 GEMM (rows=256 x toks=32 x K=16 per WG, gfx11 native WMMA).
 * Exact 11-arg drop-in for ie_gemm_f32_t64 / ie_gemm_f32_s (xs, ys, rs in bytes). */
typedef short gf_s16 __attribute__((ext_vector_type(16)));
typedef float gf_f8 __attribute__((ext_vector_type(8)));
typedef unsigned int gf_u2 __attribute__((ext_vector_type(2)));

static inline __attribute__((always_inline)) u32 gf_rne_bf16_hi32(float x) {
  const u32 u = __builtin_bit_cast(u32, x);
  return (u + 0x7FFFu + ((u >> 16) & 1u)) & 0xFFFF0000u;
}

static inline __attribute__((always_inline)) gf_u2 gf_f4_bf16(f32x4 x) {
  const u32 h0 = gf_rne_bf16_hi32(x.x), h1 = gf_rne_bf16_hi32(x.y);
  const u32 h2 = gf_rne_bf16_hi32(x.z), h3 = gf_rne_bf16_hi32(x.w);
  return (gf_u2){(h0 >> 16) | h1, (h2 >> 16) | h3};
}

static inline __attribute__((always_inline)) void gf_split_f4(f32x4 x, gf_u2 *hi, gf_u2 *lo) {
  const u32 h0 = gf_rne_bf16_hi32(x.x), h1 = gf_rne_bf16_hi32(x.y);
  const u32 h2 = gf_rne_bf16_hi32(x.z), h3 = gf_rne_bf16_hi32(x.w);
  const u32 l0 = gf_rne_bf16_hi32(x.x - __builtin_bit_cast(float, h0));
  const u32 l1 = gf_rne_bf16_hi32(x.y - __builtin_bit_cast(float, h1));
  const u32 l2 = gf_rne_bf16_hi32(x.z - __builtin_bit_cast(float, h2));
  const u32 l3 = gf_rne_bf16_hi32(x.w - __builtin_bit_cast(float, h3));
  *hi = (gf_u2){(h0 >> 16) | h1, (h2 >> 16) | h3};
  *lo = (gf_u2){(l0 >> 16) | l1, (l2 >> 16) | l3};
}

static inline __attribute__((always_inline)) gf_f8 gf_wmma1(gf_s16 a, gf_s16 b, gf_f8 acc) {
  acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, acc);
  __asm__ volatile("" : "+v"(acc));
  return acc;
}

static inline __attribute__((always_inline)) gf_f8 gf_wmma3(gf_s16 ah, gf_s16 al, gf_s16 bh, gf_s16 bl, gf_f8 acc) {
  acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(ah, bh, acc);
  acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(ah, bl, acc);
  acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(al, bh, acc);
  __asm__ volatile("" : "+v"(acc));
  return acc;
}

/* 1-WMMA BF16 F32 GEMM: double-buffered 256x32x16 LDS = 27,648 B (2 WGs/CU). */
static LDS __bf16 gf1_w[2][256u][24u] __attribute__((aligned(16)));
static LDS __bf16 gf1_x[2][32u][24u] __attribute__((aligned(16)));

KERNEL ie_gemm_f32_bf16(const G float *w, const G float *x, G float *y, u32 rows, u32 cols, const G float *bias,
                        const G float *res, u32 xs, u32 ys, u32 rs, u32 T) {
  const u32 r0 = wgid() * 256u, t0 = tokid() * 32u;
  if (r0 >= rows || t0 >= T) return;
  const u32 t = tid(), wv = t >> 5, l = lane(), h = l >> 4, c = l & 15u;
  const u32 lr = t >> 2, lc = (t & 3u) << 2;

  const G float *wrow[4];
#pragma unroll
  for (u32 p = 0u; p < 4u; p++) {
    const u32 gr = r0 + p * 64u + lr;
    wrow[p] = w + (unsigned long)(gr < rows ? gr : rows - 1u) * cols;
  }
  const int x_active = lr < 32u;
  const u32 gt = t0 + (x_active ? lr : 0u);
  const G float *xrow = (const G float *)((const G u8 *)x + (unsigned long)(gt < T ? gt : T - 1u) * xs);

  /* Stage k = 0..15 into buffer 0 */
  {
    f32x4 rw[4];
#pragma unroll
    for (u32 p = 0u; p < 4u; p++) rw[p] = *(const G f32x4 *)(wrow[p] + lc);
    const f32x4 rx = x_active ? *(const G f32x4 *)(xrow + lc) : (f32x4)(0.0f);
#pragma unroll
    for (u32 p = 0u; p < 4u; p++) *(LDSP gf_u2 *)&gf1_w[0][p * 64u + lr][lc] = gf_f4_bf16(rw[p]);
    if (x_active) *(LDSP gf_u2 *)&gf1_x[0][lr][lc] = gf_f4_bf16(rx);
  }
  lbarrier();

  gf_f8 acc00 = (gf_f8)(0.0f), acc01 = (gf_f8)(0.0f), acc10 = (gf_f8)(0.0f), acc11 = (gf_f8)(0.0f);
  u32 bf = 0u;
  for (u32 c0 = 0u; c0 < cols; c0 += 16u) {
    const int more = c0 + 16u < cols;
    f32x4 rwn[4];
    f32x4 rxn = (f32x4)(0.0f);
    if (more) {
      const u32 nc = c0 + 16u + lc;
#pragma unroll
      for (u32 p = 0u; p < 4u; p++) rwn[p] = *(const G f32x4 *)(wrow[p] + nc);
      if (x_active) rxn = *(const G f32x4 *)(xrow + nc);
    }

    const gf_s16 a0 = *(const LDSP gf_s16 *)&gf1_x[bf][c][0];
    const gf_s16 a1 = *(const LDSP gf_s16 *)&gf1_x[bf][16u + c][0];
    const gf_s16 b0 = *(const LDSP gf_s16 *)&gf1_w[bf][32u * wv + c][0];
    const gf_s16 b1 = *(const LDSP gf_s16 *)&gf1_w[bf][32u * wv + 16u + c][0];
    acc00 = gf_wmma1(a0, b0, acc00);
    acc01 = gf_wmma1(a0, b1, acc01);
    acc10 = gf_wmma1(a1, b0, acc10);
    acc11 = gf_wmma1(a1, b1, acc11);

    if (more) {
      const u32 nb = bf ^ 1u;
#pragma unroll
      for (u32 p = 0u; p < 4u; p++) *(LDSP gf_u2 *)&gf1_w[nb][p * 64u + lr][lc] = gf_f4_bf16(rwn[p]);
      if (x_active) *(LDSP gf_u2 *)&gf1_x[nb][lr][lc] = gf_f4_bf16(rxn);
    }
    lbarrier();
    bf ^= 1u;
  }

  const u32 n0 = r0 + 32u * wv + c, n1 = n0 + 16u;
#pragma unroll
  for (u32 v = 0u; v < 8u; v++) {
    const u32 tk0 = t0 + 2u * v + h;
    if (tk0 < T) {
      G float *yp = (G float *)((G u8 *)y + (unsigned long)tk0 * ys);
      const G float *rp = res ? (const G float *)((const G u8 *)res + (unsigned long)tk0 * rs) : 0;
      if (n0 < rows) yp[n0] = epilogue(acc00[v], n0, bias, rp);
      if (n1 < rows) yp[n1] = epilogue(acc01[v], n1, bias, rp);
    }
    const u32 tk1 = t0 + 16u + 2u * v + h;
    if (tk1 < T) {
      G float *yp = (G float *)((G u8 *)y + (unsigned long)tk1 * ys);
      const G float *rp = res ? (const G float *)((const G u8 *)res + (unsigned long)tk1 * rs) : 0;
      if (n0 < rows) yp[n0] = epilogue(acc10[v], n0, bias, rp);
      if (n1 < rows) yp[n1] = epilogue(acc11[v], n1, bias, rp);
    }
  }
}

/* Lossless 3-WMMA BF16-pair F32 GEMM: single-buffered 256x32x16 hi+lo LDS = 27,648 B (2 WGs/CU). */
static LDS __bf16 gf3_wh[256u][24u] __attribute__((aligned(16)));
static LDS __bf16 gf3_wl[256u][24u] __attribute__((aligned(16)));
static LDS __bf16 gf3_xh[32u][24u] __attribute__((aligned(16)));
static LDS __bf16 gf3_xl[32u][24u] __attribute__((aligned(16)));

#if defined(__GFX11__)
/* 128x64x32 double-buffered BF16 WMMA F32 GEMM: 30,720 B LDS (2 WGs/CU), full 128 B cache lines,
 * zero x_active branch, zero vmcnt(0) stalls. Grid ((rows + 127) / 128, (T + 63) / 64). */
static LDS __bf16 gf64_w[2][128u][40u] __attribute__((aligned(16))); /* 20,480 B */
static LDS __bf16 gf64_x[2][64u][40u] __attribute__((aligned(16)));  /* 10,240 B -> 30,720 B */

KERNEL ie_gemm_f32_bf16_64(const G float *w, const G float *x, G float *y, u32 rows, u32 cols, const G float *bias,
                           const G float *res, u32 xs, u32 ys, u32 rs, u32 T) {
  const u32 r0 = wgid() * 128u, t0 = tokid() * 64u;
  if (r0 >= rows || t0 >= T) return;
  const u32 t = tid(), wv = t >> 5, l = lane(), h = l >> 4, c = l & 15u;
  const u32 lr = t >> 3, lc = (t & 7u) << 2;

  const G float *wrow[4];
#pragma unroll
  for (u32 p = 0u; p < 4u; p++) {
    const u32 gr = r0 + p * 32u + lr;
    wrow[p] = w + (unsigned long)(gr < rows ? gr : rows - 1u) * cols + lc;
  }
  const G float *xrow[2];
#pragma unroll
  for (u32 p = 0u; p < 2u; p++) {
    const u32 gt = t0 + p * 32u + lr;
    xrow[p] = (const G float *)((const G u8 *)x + (unsigned long)(gt < T ? gt : T - 1u) * xs) + lc;
  }

  {
    f32x4 rw[4], rx[2];
#pragma unroll
    for (u32 p = 0u; p < 4u; p++) rw[p] = *(const G f32x4 *)wrow[p];
#pragma unroll
    for (u32 p = 0u; p < 2u; p++) rx[p] = *(const G f32x4 *)xrow[p];
#pragma unroll
    for (u32 p = 0u; p < 4u; p++) *(LDSP gf_u2 *)&gf64_w[0][p * 32u + lr][lc] = gf_f4_bf16(rw[p]);
#pragma unroll
    for (u32 p = 0u; p < 2u; p++) *(LDSP gf_u2 *)&gf64_x[0][p * 32u + lr][lc] = gf_f4_bf16(rx[p]);
  }
  lbarrier();

  const u32 wm = (wv & 1u) * 32u, wn = (wv >> 1) * 32u;
  gf_f8 acc00 = (gf_f8)(0.0f), acc01 = (gf_f8)(0.0f), acc10 = (gf_f8)(0.0f), acc11 = (gf_f8)(0.0f);
  u32 bf = 0u;
  for (u32 c0 = 0u; c0 < cols; c0 += 32u) {
    const int more = c0 + 32u < cols;
    f32x4 rwn[4], rxn[2];
    if (more) {
      const u32 nc = c0 + 32u;
#pragma unroll
      for (u32 p = 0u; p < 4u; p++) rwn[p] = *(const G f32x4 *)(wrow[p] + nc);
#pragma unroll
      for (u32 p = 0u; p < 2u; p++) rxn[p] = *(const G f32x4 *)(xrow[p] + nc);
    }

#pragma unroll
    for (u32 kh = 0u; kh < 32u; kh += 16u) {
      const gf_s16 a0 = *(const LDSP gf_s16 *)&gf64_x[bf][wm + c][kh];
      const gf_s16 a1 = *(const LDSP gf_s16 *)&gf64_x[bf][wm + 16u + c][kh];
      const gf_s16 b0 = *(const LDSP gf_s16 *)&gf64_w[bf][wn + c][kh];
      const gf_s16 b1 = *(const LDSP gf_s16 *)&gf64_w[bf][wn + 16u + c][kh];
      acc00 = gf_wmma1(a0, b0, acc00);
      acc01 = gf_wmma1(a0, b1, acc01);
      acc10 = gf_wmma1(a1, b0, acc10);
      acc11 = gf_wmma1(a1, b1, acc11);
    }

    if (more) {
      const u32 nb = bf ^ 1u;
#pragma unroll
      for (u32 p = 0u; p < 4u; p++) *(LDSP gf_u2 *)&gf64_w[nb][p * 32u + lr][lc] = gf_f4_bf16(rwn[p]);
#pragma unroll
      for (u32 p = 0u; p < 2u; p++) *(LDSP gf_u2 *)&gf64_x[nb][p * 32u + lr][lc] = gf_f4_bf16(rxn[p]);
    }
    lbarrier();
    bf ^= 1u;
  }

  const u32 n0 = r0 + wn + c, n1 = n0 + 16u;
  const float b0v = (bias && n0 < rows) ? bias[n0] : 0.0f;
  const float b1v = (bias && n1 < rows) ? bias[n1] : 0.0f;
#pragma unroll
  for (u32 v = 0u; v < 8u; v++) {
    const u32 tk0 = t0 + wm + 2u * v + h;
    if (tk0 < T) {
      G float *yp = (G float *)((G u8 *)y + (unsigned long)tk0 * ys);
      const G float *rp = res ? (const G float *)((const G u8 *)res + (unsigned long)tk0 * rs) : 0;
      if (n0 < rows) yp[n0] = acc00[v] + b0v + (rp ? rp[n0] : 0.0f);
      if (n1 < rows) yp[n1] = acc01[v] + b1v + (rp ? rp[n1] : 0.0f);
    }
    const u32 tk1 = t0 + wm + 16u + 2u * v + h;
    if (tk1 < T) {
      G float *yp = (G float *)((G u8 *)y + (unsigned long)tk1 * ys);
      const G float *rp = res ? (const G float *)((const G u8 *)res + (unsigned long)tk1 * rs) : 0;
      if (n0 < rows) yp[n0] = acc10[v] + b0v + (rp ? rp[n0] : 0.0f);
      if (n1 < rows) yp[n1] = acc11[v] + b1v + (rp ? rp[n1] : 0.0f);
    }
  }
}
#endif

#if defined(__GFX11__)
/* === Patch 10C: ie_gemm_f32_bf16_256x64 (1 WG = all 256 rows x 64 tok, NT X + L2-hot W, 15,360 B LDS, 118v/12w) === */
static LDS __bf16 gf256_w[256u][24u] __attribute__((aligned(16))); /* 12,288 B */
static LDS __bf16 gf256_x[64u][24u]  __attribute__((aligned(16))); /*  3,072 B -> 15,360 B = 3 WGs/CU */

typedef short gf256_s8 __attribute__((ext_vector_type(8)));
static inline __attribute__((always_inline)) gf_s16 gf256_ld16(const LDSP __bf16 *p) {
  const gf256_s8 a = *(const LDSP gf256_s8 *)p, b = *(const LDSP gf256_s8 *)(p + 8u);
  return __builtin_shufflevector(a, b, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
}

KERNEL ie_gemm_f32_bf16_256x64(const G float *W, const G float *X, G float *Y, u32 rows, u32 cols, const G float *bias,
                               const G float *res, u32 xs, u32 ys, u32 rs, u32 T) {
  const u32 rb = wgid() * 256u, t0 = tokid() * 64u;
  if (rb >= rows || t0 >= T) return;
  const u32 nt = T - t0 < 64u ? T - t0 : 64u;
  const u32 th = tid(), w = th >> 5, l = lane(), hl = l >> 4, rl = l & 15u;

  const u32 xr = th >> 2, xc4 = (th & 3u) * 4u;
  const u32 tx_clamped = t0 + (xr < nt ? xr : 0u);
  const G float *xp = (const G float *)((const G u8 *)X + (unsigned long)tx_clamped * xs) + xc4;
  const u32 rmax = rows - 1u;
  const u32 wr0 = rb + xr < rows ? rb + xr : rmax;
  const u32 wr1 = rb + xr + 64u < rows ? rb + xr + 64u : rmax;
  const u32 wr2 = rb + xr + 128u < rows ? rb + xr + 128u : rmax;
  const u32 wr3 = rb + xr + 192u < rows ? rb + xr + 192u : rmax;
  const G float *w_base = W + xc4;

  f32x4 rx  = __builtin_nontemporal_load((const G f32x4 *)xp);
  f32x4 rw0 = *(const G f32x4 *)(w_base + (unsigned long)wr0 * cols);
  f32x4 rw1 = *(const G f32x4 *)(w_base + (unsigned long)wr1 * cols);
  f32x4 rw2 = *(const G f32x4 *)(w_base + (unsigned long)wr2 * cols);
  f32x4 rw3 = *(const G f32x4 *)(w_base + (unsigned long)wr3 * cols);

  gf_f8 acc[2][4];
#pragma unroll
  for (u32 i = 0; i < 2u; i++)
#pragma unroll
    for (u32 j = 0; j < 4u; j++) acc[i][j] = (gf_f8)(0.0f);

  for (u32 k = 0u; k < cols; k += 16u) {
    *(LDSP gf_u2 *)&gf256_x[xr][xc4] = gf_f4_bf16(rx);
    *(LDSP gf_u2 *)&gf256_w[xr +   0u][xc4] = gf_f4_bf16(rw0);
    *(LDSP gf_u2 *)&gf256_w[xr +  64u][xc4] = gf_f4_bf16(rw1);
    *(LDSP gf_u2 *)&gf256_w[xr + 128u][xc4] = gf_f4_bf16(rw2);
    *(LDSP gf_u2 *)&gf256_w[xr + 192u][xc4] = gf_f4_bf16(rw3);
    lbarrier();

    const u32 kn = k + 16u < cols ? k + 16u : k;
    rx  = __builtin_nontemporal_load((const G f32x4 *)(xp + kn));
    rw0 = *(const G f32x4 *)(w_base + (unsigned long)wr0 * cols + kn);
    rw1 = *(const G f32x4 *)(w_base + (unsigned long)wr1 * cols + kn);
    rw2 = *(const G f32x4 *)(w_base + (unsigned long)wr2 * cols + kn);
    rw3 = *(const G f32x4 *)(w_base + (unsigned long)wr3 * cols + kn);

    {
      const gf_s16 b0 = gf256_ld16(&gf256_w[32u * w + rl][0]);
#pragma unroll
      for (u32 j = 0; j < 4u; j++) {
        const gf_s16 aj = gf256_ld16(&gf256_x[16u * j + rl][0]);
        acc[0][j] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(aj, b0, acc[0][j]);
        __asm__ volatile("" : "+v"(acc[0][j]));
      }
    }
    {
      const gf_s16 b1 = gf256_ld16(&gf256_w[32u * w + 16u + rl][0]);
#pragma unroll
      for (u32 j = 0; j < 4u; j++) {
        const gf_s16 aj = gf256_ld16(&gf256_x[16u * j + rl][0]);
        acc[1][j] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(aj, b1, acc[1][j]);
        __asm__ volatile("" : "+v"(acc[1][j]));
      }
    }
    lbarrier();
  }

  float bv0 = 0.0f, bv1 = 0.0f;
  const u32 r0 = rb + 32u * w + rl, r1 = r0 + 16u;
  if (bias) {
    if (r0 < rows) bv0 = bias[r0];
    if (r1 < rows) bv1 = bias[r1];
  }
#pragma unroll
  for (u32 j = 0; j < 4u; j++) {
    if (16u * j >= nt) break;
#pragma clang loop unroll(disable)
    for (u32 v = 0; v < 8u; v++) {
      const u32 pj = 16u * j + 2u * v + hl;
      if (pj >= nt) continue;
      const u32 tok = t0 + pj;
      G float *yr = (G float *)((G u8 *)Y + (unsigned long)tok * ys);
      const G float *rr = res ? (const G float *)((const G u8 *)res + (unsigned long)tok * rs) : 0;
      if (r0 < rows) yr[r0] = acc[0][j][v] + bv0 + (rr ? rr[r0] : 0.0f);
      if (r1 < rows) yr[r1] = acc[1][j][v] + bv1 + (rr ? rr[r1] : 0.0f);
    }
  }
}
#endif

KERNEL ie_gemm_f32_bf16p(const G float *w, const G float *x, G float *y, u32 rows, u32 cols, const G float *bias,
                         const G float *res, u32 xs, u32 ys, u32 rs, u32 T) {
  const u32 r0 = wgid() * 256u, t0 = tokid() * 32u;
  if (r0 >= rows || t0 >= T) return;
  const u32 t = tid(), wv = t >> 5, l = lane(), h = l >> 4, c = l & 15u;
  const u32 lr = t >> 2, lc = (t & 3u) << 2;

  const G float *wrow[4];
#pragma unroll
  for (u32 p = 0u; p < 4u; p++) {
    const u32 gr = r0 + p * 64u + lr;
    wrow[p] = w + (unsigned long)(gr < rows ? gr : rows - 1u) * cols;
  }
  const int x_active = lr < 32u;
  const u32 gt = t0 + (x_active ? lr : 0u);
  const G float *xrow = (const G float *)((const G u8 *)x + (unsigned long)(gt < T ? gt : T - 1u) * xs);

  f32x4 rwc[4];
#pragma unroll
  for (u32 p = 0u; p < 4u; p++) rwc[p] = *(const G f32x4 *)(wrow[p] + lc);
  f32x4 rxc = x_active ? *(const G f32x4 *)(xrow + lc) : (f32x4)(0.0f);

  gf_f8 acc00 = (gf_f8)(0.0f), acc01 = (gf_f8)(0.0f), acc10 = (gf_f8)(0.0f), acc11 = (gf_f8)(0.0f);
  for (u32 c0 = 0u; c0 < cols; c0 += 16u) {
#pragma unroll
    for (u32 p = 0u; p < 4u; p++) {
      gf_u2 wh, wl;
      gf_split_f4(rwc[p], &wh, &wl);
      *(LDSP gf_u2 *)&gf3_wh[p * 64u + lr][lc] = wh;
      *(LDSP gf_u2 *)&gf3_wl[p * 64u + lr][lc] = wl;
    }
    if (x_active) {
      gf_u2 xh, xl;
      gf_split_f4(rxc, &xh, &xl);
      *(LDSP gf_u2 *)&gf3_xh[lr][lc] = xh;
      *(LDSP gf_u2 *)&gf3_xl[lr][lc] = xl;
    }
    lbarrier();

    const int more = c0 + 16u < cols;
    if (more) {
      const u32 nc = c0 + 16u + lc;
#pragma unroll
      for (u32 p = 0u; p < 4u; p++) rwc[p] = *(const G f32x4 *)(wrow[p] + nc);
      if (x_active) rxc = *(const G f32x4 *)(xrow + nc);
    }

    const gf_s16 a0h = *(const LDSP gf_s16 *)&gf3_xh[c][0];
    const gf_s16 a0l = *(const LDSP gf_s16 *)&gf3_xl[c][0];
    const gf_s16 a1h = *(const LDSP gf_s16 *)&gf3_xh[16u + c][0];
    const gf_s16 a1l = *(const LDSP gf_s16 *)&gf3_xl[16u + c][0];
    const gf_s16 b0h = *(const LDSP gf_s16 *)&gf3_wh[32u * wv + c][0];
    const gf_s16 b0l = *(const LDSP gf_s16 *)&gf3_wl[32u * wv + c][0];
    const gf_s16 b1h = *(const LDSP gf_s16 *)&gf3_wh[32u * wv + 16u + c][0];
    const gf_s16 b1l = *(const LDSP gf_s16 *)&gf3_wl[32u * wv + 16u + c][0];
    acc00 = gf_wmma3(a0h, a0l, b0h, b0l, acc00);
    acc01 = gf_wmma3(a0h, a0l, b1h, b1l, acc01);
    acc10 = gf_wmma3(a1h, a1l, b0h, b0l, acc10);
    acc11 = gf_wmma3(a1h, a1l, b1h, b1l, acc11);
    lbarrier();
  }

  const u32 n0 = r0 + 32u * wv + c, n1 = n0 + 16u;
#pragma unroll
  for (u32 v = 0u; v < 8u; v++) {
    const u32 tk0 = t0 + 2u * v + h;
    if (tk0 < T) {
      G float *yp = (G float *)((G u8 *)y + (unsigned long)tk0 * ys);
      const G float *rp = res ? (const G float *)((const G u8 *)res + (unsigned long)tk0 * rs) : 0;
      if (n0 < rows) yp[n0] = epilogue(acc00[v], n0, bias, rp);
      if (n1 < rows) yp[n1] = epilogue(acc01[v], n1, bias, rp);
    }
    const u32 tk1 = t0 + 16u + 2u * v + h;
    if (tk1 < T) {
      G float *yp = (G float *)((G u8 *)y + (unsigned long)tk1 * ys);
      const G float *rp = res ? (const G float *)((const G u8 *)res + (unsigned long)tk1 * rs) : 0;
      if (n0 < rows) yp[n0] = epilogue(acc10[v], n0, bias, rp);
      if (n1 < rows) yp[n1] = epilogue(acc11[v], n1, bias, rp);
    }
  }
}
#endif

/* ---------------------------------------------------------- elementwise */

KERNEL ie_bias(G float *a, const G float *w, u32 n) {
  const u32 i = wgid() * NT + tid();
  if (i < n) a[i] += w[i];
}

KERNEL ie_add(const G float *a, const G float *b, G float *c, u32 n) {
  const u32 i = wgid() * NT + tid();
  if (i < n) c[i] = a[i] + b[i];
}

/* b[t] = a[t]: n floats per token (grid y: token; strides in floats) */
KERNEL ie_copy_rows(const G float *a, G float *b, u32 n, u32 as, u32 bs) {
  const u32 i = wgid() * NT + tid(), t = tokid();
  if (i < n) b[t * bs + i] = a[t * as + i];
}

/* ------------------------------------------------------------- DFlash 2 */

/* The two-tap dynamic convolution along the tokens of the run (grid y:
 * token t): b[t][c] = res[t][c] + sum_{o < 2, o <= t} (base[w][o][c] +
 * dyn[t][w][o][c / gs]) * a[t - o][c], w = which (base [2][2][n], dyn per
 * token [2][2][n / gs]; strides in floats). */
KERNEL ie_df_conv(const G float *a, G float *b, const G float *dyn, const G float *base, const G float *res, u32 n,
                  u32 which, u32 gs, u32 as, u32 bs, u32 ds, u32 rs) {
  const u32 c = wgid() * NT + tid(), t = tokid();
  if (c >= n) return;
  const u32 ng = n / gs;
  float acc = 0.0f;
  for (u32 o = 0; o < 2u && o <= t; o++) {
    const float x = a[(t - o) * as + c];
    acc += base[(which * 2u + o) * n + c] * x;
    acc += dyn[t * ds + (which * 2u + o) * ng + c / gs] * x;
  }
  b[t * bs + c] = res ? res[t * rs + c] + acc : acc;
}

/* DFlash per head RMSNorm, RoPE (NEOX: pairs (i, i + hd/2), all hd dims)
 * and the KV store, for token t (grid y) at position pos + t. x: [q (nh
 * heads) | k (nkv heads) | v (nkv heads)] of hd each (stride xs floats).
 * Workgroup h < nh: q head h (in place); nh <= h < nh + nkv: k head (to kc);
 * then nkv workgroups copy the v heads (to vc). kc, vc: [ring][nkv*hd], the
 * row of position p is p % ring (ring > the window + the block). */
static LDS float dfq_x[256];
KERNEL ie_df_qkv(G float *x, u32 xs, const G float *qw, const G float *kw, G float *kc, G float *vc, u32 nh, u32 nkv,
                 u32 hd, u32 pos, float eps, float base, u32 ring) {
  const u32 h = wgid(), t = tokid(), i = tid(), kvd = nkv * hd, p = pos + t, row = p % ring; /* the cache row of position p */
  G float *xt = x + (unsigned long)t * xs;
  if (h >= nh + nkv) { /* v */
    const u32 kh = h - nh - nkv;
    if (i < hd) vc[(unsigned long)row * kvd + kh * hd + i] = xt[nh * hd + kvd + kh * hd + i];
    return;
  }
  G float *v = xt + h * hd; /* q heads, then k heads: contiguous */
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
    else kc[(unsigned long)row * kvd + (h - nh) * hd + i] = o;
  }
}

/* DFlash attention of the query heads of token t (grid y) at position
 * pos + t over the drafter KV cache: the positions lo .. pos + T - 1, lo =
 * max(0, pos + t - (win - 1)) (non-causal inside the block, a sliding
 * window). Workgroup: query head h (GQA: KV head h / (nh / nkv)). q: [q |
 * k | v] rows of stride qs floats; out rows of stride os floats. */
#define DFA_MAX 4112u /* window + block: DFlash2 2048 + 16, the Qwen3.5 DFlash v1 drafters 4096 + 16 */
static LDS float dfa_s[DFA_MAX];
static LDS float dfa_q[256];
KERNEL ie_df_attn(const G float *q, u32 qs, G float *out, u32 os, const G float *kc, const G float *vc, u32 pos, u32 T, u32 nh,
                  u32 nkv, u32 hd, u32 win, u32 ring) {
  const u32 h = wgid(), t = tokid(), i = tid(), kh = h / (nh / nkv), kvd = nkv * hd;
  const u32 causal = win >> 31u;
  win &= 0x7FFFFFFFu;
  const u32 p = pos + t, hi = causal ? p + 1u : pos + T;
  u32 lo = p + 1u > win ? p + 1u - win : 0u; /* keys lo .. hi - 1 */
  if (hi - lo > DFA_MAX) lo = hi - DFA_MAX;  /* (the loader keeps win + block <= DFA_MAX) the newest keys */
  const u32 nk = hi - lo;
  const G float *qh = q + (unsigned long)t * qs + h * hd;
  if (i < hd) dfa_q[i] = qh[i];
  barrier();
  const float scale = 1.0f / __builtin_sqrtf((float)hd);
  const u32 w = i >> 5, l = lane();
  for (u32 j = w; j < nk; j += 8u) { /* a wave per key */
    const G float *kr = kc + (unsigned long)((lo + j) % ring) * kvd + kh * hd;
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
    const float e = __builtin_expf(dfa_s[j] - M);
    dfa_s[j] = e;
    sv += e;
  }
  const float L = wg_sum(sv); /* its barrier: dfa_s complete */
  if (i < hd) {
    float o = 0.0f;
    for (u32 j = 0; j < nk; j++) o += dfa_s[j] * vc[(unsigned long)((lo + j) % ring) * kvd + kh * hd + i];
    out[(unsigned long)t * os + h * hd + i] = o / L;
  }
}

/* The same attention with the reads shared (GQA, 4 query heads per KV head, hd 128): workgroup = (KV head kh, token
 * t), the keys of ie_df_attn's range; each key and value row is read once for the 4 heads. The 8 waves take keys
 * j = w, w + 8, ... with an online softmax per head (lane: dims 4 l .. 4 l + 3), merged in LDS at the end. Not
 * bitwise ie_df_attn (another summation order): the drafter's output only picks the drafts. */
#define DFG_G 4u
static LDS float dfg_o[8][DFG_G][128];
static LDS float dfg_m[8][DFG_G], dfg_l[8][DFG_G];
KERNEL ie_df_attn_g(const G float *q, u32 qs, G float *out, u32 os, const G float *kc, const G float *vc, u32 pos, u32 T, u32 nh,
                    u32 nkv, u32 hd, u32 win, u32 ring) {
  (void)hd;
  const u32 sub = nh / (nkv * DFG_G), kh = wgid() / sub, h0 = wgid() * DFG_G;
  const u32 t = tokid(), w = tid() >> 5, l = lane(), kvd = nkv * 128u;
  const u32 causal = win >> 31u;
  win &= 0x7FFFFFFFu;
  const u32 p = pos + t, hi = causal ? p + 1u : pos + T;
  u32 lo = p + 1u > win ? p + 1u - win : 0u;
  if (hi - lo > DFA_MAX) lo = hi - DFA_MAX;
  const u32 nk = hi - lo;
  const float scale = 1.0f / __builtin_sqrtf(128.0f);
  f32x4 qv[DFG_G], o[DFG_G];
  float m[DFG_G], s[DFG_G];
_Pragma("unroll")
  for (u32 g = 0; g < DFG_G; g++) {
    qv[g] = *(const G f32x4 *)(q + (unsigned long)t * qs + (h0 + g) * 128u + 4u * l) * scale;
    o[g] = (f32x4){0.0f, 0.0f, 0.0f, 0.0f}, m[g] = -__builtin_inff(), s[g] = 0.0f;
  }
  const G float *kb = kc + kh * 128u + 4u * l, *vb = vc + kh * 128u + 4u * l;
  for (u32 j = w; j < nk; j += 16u) { /* two keys per pass: j and j + 8 (their loads go out together) */
    const int two = j + 8u < nk;
    const unsigned long r0 = (unsigned long)((lo + j) % ring) * kvd, r1 = two ? (unsigned long)((lo + j + 8u) % ring) * kvd : r0;
    const f32x4 k0 = *(const G f32x4 *)(kb + r0), v0 = *(const G f32x4 *)(vb + r0);
    const f32x4 k1 = *(const G f32x4 *)(kb + r1), v1 = *(const G f32x4 *)(vb + r1);
_Pragma("unroll")
    for (u32 g = 0; g < DFG_G; g++) {
      const f32x4 a = qv[g] * k0, b = qv[g] * k1;
      const float d0 = wave_sum_all(a.x + a.y + a.z + a.w);
      const float d1 = two ? wave_sum_all(b.x + b.y + b.z + b.w) : -__builtin_inff();
      const float mn = __builtin_fmaxf(m[g], __builtin_fmaxf(d0, d1));
      const float c = __builtin_expf(m[g] - mn), e0 = __builtin_expf(d0 - mn), e1 = two ? __builtin_expf(d1 - mn) : 0.0f;
      s[g] = s[g] * c + e0 + e1;
      o[g] = o[g] * c + v0 * e0 + v1 * e1;
      m[g] = mn;
    }
  }
_Pragma("unroll")
  for (u32 g = 0; g < DFG_G; g++) {
    dfg_o[w][g][4u * l] = o[g].x, dfg_o[w][g][4u * l + 1u] = o[g].y;
    dfg_o[w][g][4u * l + 2u] = o[g].z, dfg_o[w][g][4u * l + 3u] = o[g].w;
    if (l == 0u) dfg_m[w][g] = m[g], dfg_l[w][g] = s[g];
  }
  barrier();
  for (u32 x = tid(); x < DFG_G * 128u; x += NT) { /* output (head g, dim i) */
    const u32 g = x / 128u, i = x % 128u;
    float M = -__builtin_inff();
    for (u32 v = 0; v < 8u; v++) M = __builtin_fmaxf(M, dfg_m[v][g]);
    float L = 0.0f, O = 0.0f;
    for (u32 v = 0; v < 8u; v++) {
      const float f = dfg_m[v][g] == -__builtin_inff() ? 0.0f : __builtin_expf(dfg_m[v][g] - M); /* a wave with no keys */
      L += dfg_l[v][g] * f, O += dfg_o[v][g][i] * f;
    }
    out[(unsigned long)t * os + (h0 + g) * 128u + i] = O / L;
  }
}
/* Zero-barrier 8-wave NT + exp2f + fused Q8 DFlash2 GQA=4/8 attention: grid (nh / 4, T), block 256.
 * Keeps ie_df_attn_g's zero-barrier 8-wave key-parallel loop, eliminates 512 % ring divisions via
 * incremental wrap, uses NT 128-bit K/V loads + hardware exp2f, and calls quant_wave directly (-5 launches). */
KERNEL ie_df_attn_g2(const G float *q, u32 qs, G float *out, u32 os, G u8 *oq, u32 qstr, const G float *kc,
                     const G float *vc, u32 pos, u32 T, u32 nh, u32 nkv, u32 hd, u32 win, u32 ring) {
  (void)hd;
  const u32 sub = nh / (nkv * 4u), kh = wgid() / sub, h0 = wgid() * 4u;
  const u32 t = tokid(), w = tid() >> 5, l = lane(), kvd = nkv * 128u;
  const u32 causal = win >> 31u;
  win &= 0x7FFFFFFFu;
  const u32 p = pos + t, hi = causal ? p + 1u : pos + T;
  u32 lo = p + 1u > win ? p + 1u - win : 0u;
  if (hi - lo > DFA_MAX) lo = hi - DFA_MAX;
  const u32 nk = hi - lo;
  const float scale = 0.12751748809725365f; /* log2(e) / sqrt(128) */
  f32x4 qv[4], o[4];
  float m[4], s[4];
#pragma unroll
  for (u32 g = 0; g < 4u; g++) {
    qv[g] = *(const G f32x4 *)(q + (unsigned long)t * qs + (h0 + g) * 128u + 4u * l) * scale;
    o[g] = (f32x4){0.0f, 0.0f, 0.0f, 0.0f}, m[g] = -__builtin_inff(), s[g] = 0.0f;
  }
  const G float *kb = kc + kh * 128u + 4u * l, *vb = vc + kh * 128u + 4u * l;
  u32 idx0 = (lo + w) % ring;
  u32 idx1 = idx0 + 8u;
  if (idx1 >= ring) idx1 -= ring;
  const int fast_wrap = ring >= 16u;
  for (u32 j = w; j < nk; j += 16u) {
    const int two = j + 8u < nk;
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
    for (u32 g = 0; g < 4u; g++) {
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
#pragma unroll
  for (u32 g = 0; g < 4u; g++) {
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
    for (u32 v = 0; v < 8u; v++) M = __builtin_fmaxf(M, dfg_m[v][g]);
    float L = 0.0f, O = 0.0f;
    for (u32 v = 0; v < 8u; v++) {
      const float f = dfg_m[v][g] == -__builtin_inff() ? 0.0f : __builtin_exp2f(dfg_m[v][g] - M);
      L += dfg_l[v][g] * f, O += dfg_o[v][g][i] * f;
    }
    const float y = O / L;
    if (ot) ot[(h0 + g) * 128u + i] = y;
    if (qt) quant_wave(y, (h0 + g) * 4u + (blk & 3u), qt, nb_q);
  }
}
/* Single-KV-pass T=2..16 hd=128 grp=8 FP16 WMMA DFlash2 Attention v2 (32-key tiles, VGPR m/ls, ballot rescale skip).
 * Reads the FP32 ring KV cache ONCE for all T<=16 tokens x 8 query heads (16x less KV traffic than ie_df_attn_g2).
 * 32 keys/tile: 2x fewer barriers & softmax rounds, 8x overlapped global_load_b128, 4x b64 V-transpose, 0 h16_sum in loop.
 * LDS: 27,652 B (27.0 KB -> 2 WGs/CU), 0 spills, 0 ds_bpermute. */
#if defined(__GFX11__)
#define DFW_PSZ 132u
typedef _Float16 dfw_h4 __attribute__((ext_vector_type(4)));
static LDS union {
  f16 k[32][136];             /* 8,704 B (32 keys x 128 dims, 16B aligned stride 136) */
  float ob[8][128];           /* 4,096 B (final per-wave output + quant_wave scratch) */
} dfw_ko __attribute__((aligned(16)));
/* 32 dim-groups x (4 dims * 32 keys + 8 pad f16) = 8,704 B: 16B-aligned rows, 8B b64 writes, 0-overlap b128 reads */
static LDS f16 dfw_vt[32][136] __attribute__((aligned(16)));
static LDS f16 dfw_p[8][16][40] __attribute__((aligned(16))); /* 10,240 B */
static LDS u32 dfw_last_wg;                                   /*      4 B -> total 27,652 B (2 WGs/CU) */

static inline __attribute__((always_inline)) iwc_h16 dfw_ld(const LDSP f16 *p) {
  const h8 a = *(const LDSP h8 *)p, b = *(const LDSP h8 *)(p + 8);
  return __builtin_shufflevector(a, b, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
}

static inline __attribute__((always_inline)) float dfw_exp2f(float x) {
#if defined(__AMDGCN__)
  float r;
  __asm__("v_exp_f32 %0, %1" : "=v"(r) : "v"(x));
  return r;
#else
  return __builtin_exp2f(x);
#endif
}

static inline __attribute__((always_inline)) float dfw_h16_max(float x) {
  x = __builtin_fmaxf(x, I2F(__builtin_amdgcn_update_dpp(F2I(x), F2I(x), 0xB1, 0xF, 0xF, false)));
  x = __builtin_fmaxf(x, I2F(__builtin_amdgcn_update_dpp(F2I(x), F2I(x), 0x4E, 0xF, 0xF, false)));
  x = __builtin_fmaxf(x, I2F(__builtin_amdgcn_ds_swizzle(F2I(x), 0x101F)));
  x = __builtin_fmaxf(x, I2F(__builtin_amdgcn_ds_swizzle(F2I(x), 0x201F)));
  return x;
}

static inline __attribute__((always_inline)) float dfw_h16_sum(float x) {
  x += I2F(__builtin_amdgcn_update_dpp(F2I(x), F2I(x), 0xB1, 0xF, 0xF, false));
  x += I2F(__builtin_amdgcn_update_dpp(F2I(x), F2I(x), 0x4E, 0xF, 0xF, false));
  x += I2F(__builtin_amdgcn_ds_swizzle(F2I(x), 0x101F));
  x += I2F(__builtin_amdgcn_ds_swizzle(F2I(x), 0x201F));
  return x;
}

KERNEL ie_df_attn_wmma(const G float *q, u32 qs, G float *out, u32 os, G u8 *oq, u32 qstr,
                       const G float *kc, const G float *vc, G float *part, G u32 *count,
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

  /* Load scaled Q across ALL 128 dims into h8 qa[8] (32 VGPRs/wave) */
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
  const int pow2_ring = (ring & (ring - 1u)) == 0u;
  const u32 rmask = ring - 1u;

  for (u32 kb = kb0; kb < kb1; kb += 32u) {
    u32 ti = t_id;
    __asm__ volatile("" : "+v"(ti));
    const u32 lr0 = ti >> 5, lc4 = ti & 31u; /* wave lr0 loads 4 consecutive keys x 128 dims (32 lanes x 4 floats) */
    const int full_unmasked = (kb >= k_lo_all) && (causal ? (kb + 31u <= pos) : (kb + 31u < k_hi));
    const u32 p0 = kb + 4u * lr0;
    const u32 r0 = pow2_ring ? (p0 & rmask) : (p0 % ring);
    const u32 r1 = pow2_ring ? ((p0 + 1u) & rmask) : (r0 + 1u == ring ? 0u : r0 + 1u);
    const u32 r2 = pow2_ring ? ((p0 + 2u) & rmask) : (r1 + 1u == ring ? 0u : r1 + 1u);
    const u32 r3 = pow2_ring ? ((p0 + 3u) & rmask) : (r2 + 1u == ring ? 0u : r2 + 1u);
    const G float *kc_h = kc + kh_off + 4u * lc4;
    const G float *vc_h = vc + kh_off + 4u * lc4;
    const unsigned long o0 = (unsigned long)r0 * kvd, o1 = (unsigned long)r1 * kvd;
    const unsigned long o2 = (unsigned long)r2 * kvd, o3 = (unsigned long)r3 * kvd;
    f32x4 k0v, k1v, k2v, k3v, v0v, v1v, v2v, v3v;
    if (full_unmasked) {
      k0v = __builtin_nontemporal_load((const G f32x4 *)(kc_h + o0));
      k1v = __builtin_nontemporal_load((const G f32x4 *)(kc_h + o1));
      k2v = __builtin_nontemporal_load((const G f32x4 *)(kc_h + o2));
      k3v = __builtin_nontemporal_load((const G f32x4 *)(kc_h + o3));
      v0v = __builtin_nontemporal_load((const G f32x4 *)(vc_h + o0));
      v1v = __builtin_nontemporal_load((const G f32x4 *)(vc_h + o1));
      v2v = __builtin_nontemporal_load((const G f32x4 *)(vc_h + o2));
      v3v = __builtin_nontemporal_load((const G f32x4 *)(vc_h + o3));
    } else {
      const f32x4 z4 = (f32x4){0.0f, 0.0f, 0.0f, 0.0f};
      k0v = p0 < k_hi ? __builtin_nontemporal_load((const G f32x4 *)(kc_h + o0)) : z4;
      k1v = p0 + 1u < k_hi ? __builtin_nontemporal_load((const G f32x4 *)(kc_h + o1)) : z4;
      k2v = p0 + 2u < k_hi ? __builtin_nontemporal_load((const G f32x4 *)(kc_h + o2)) : z4;
      k3v = p0 + 3u < k_hi ? __builtin_nontemporal_load((const G f32x4 *)(kc_h + o3)) : z4;
      v0v = p0 < k_hi ? __builtin_nontemporal_load((const G f32x4 *)(vc_h + o0)) : z4;
      v1v = p0 + 1u < k_hi ? __builtin_nontemporal_load((const G f32x4 *)(vc_h + o1)) : z4;
      v2v = p0 + 2u < k_hi ? __builtin_nontemporal_load((const G f32x4 *)(vc_h + o2)) : z4;
      v3v = p0 + 3u < k_hi ? __builtin_nontemporal_load((const G f32x4 *)(vc_h + o3)) : z4;
    }
    *(LDSP dfw_h4 *)(dfw_ko.k[4u * lr0] + 4u * lc4) = (dfw_h4){(f16)k0v[0], (f16)k0v[1], (f16)k0v[2], (f16)k0v[3]};
    *(LDSP dfw_h4 *)(dfw_ko.k[4u * lr0 + 1u] + 4u * lc4) = (dfw_h4){(f16)k1v[0], (f16)k1v[1], (f16)k1v[2], (f16)k1v[3]};
    *(LDSP dfw_h4 *)(dfw_ko.k[4u * lr0 + 2u] + 4u * lc4) = (dfw_h4){(f16)k2v[0], (f16)k2v[1], (f16)k2v[2], (f16)k2v[3]};
    *(LDSP dfw_h4 *)(dfw_ko.k[4u * lr0 + 3u] + 4u * lc4) = (dfw_h4){(f16)k3v[0], (f16)k3v[1], (f16)k3v[2], (f16)k3v[3]};
    LDSP f16 *vgrp = dfw_vt[lc4] + 4u * lr0;
#pragma unroll
    for (u32 e = 0; e < 4u; e++) {
      *(LDSP dfw_h4 *)(vgrp + 32u * e) = (dfw_h4){(f16)v0v[e], (f16)v1v[e], (f16)v2v[e], (f16)v3v[e]};
    }
    lbarrier();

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

  /* Reduce per-lane lsv[v] ONCE after KV loop and store split partials into part */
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

  /* Atomic barrier across splits for kh; last split reduces all npair pairs + fused quant_wave */
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
  barrier();
  if (t_id == 0u) {
    dfw_last_wg = __scoped_atomic_fetch_add(&count[kh], 1u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE) + 1u == ns_df;
  }
  barrier();
  if (!dfw_last_wg) return;
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
  if (t_id == 0u) count[kh] = 0u;

  const u32 l = t_id & 31u;
  const u32 nb_q = nh * 4u;
  for (u32 pi = w; pi < npair; pi += 8u) {
    const u32 j = pi >> 3, h = kh * 8u + (pi & 7u);
    const G float *pb = part + (unsigned long)j * pst + (unsigned long)h * ns_df * DFW_PSZ;
    float M2 = -__builtin_inff();
    for (u32 k = 0; k < ns_df; k++) {
      const G float *p = pb + (unsigned long)k * DFW_PSZ;
      if (p[1] > 0.0f) M2 = __builtin_fmaxf(M2, p[0]);
    }
    float L2 = 0.0f;
    f32x4 a0 = (f32x4){0.0f, 0.0f, 0.0f, 0.0f};
    for (u32 k = 0; k < ns_df; k++) {
      const G float *p = pb + (unsigned long)k * DFW_PSZ;
      const float lk = p[1];
      const float wt = lk > 0.0f ? dfw_exp2f(p[0] - M2) : 0.0f;
      L2 += lk * wt;
      a0 += *(const G f32x4 *)(p + 4u + 4u * l) * wt;
    }
    *(LDSP f32x4 *)(dfw_ko.ob[w] + 4u * l) = a0 / L2;
    __asm__ volatile(IE_ASM_WAIT_DS ::: "memory");
    G float *ot = out ? out + (unsigned long)j * os + (unsigned long)h * 128ul : (G float *)0;
    G u8 *qt = oq ? oq + (unsigned long)j * qstr : (G u8 *)0;
#pragma unroll
    for (u32 b4 = 0; b4 < 4u; b4++) {
      const float y = dfw_ko.ob[w][32u * b4 + l];
      if (ot) ot[32u * b4 + l] = y;
      if (qt) quant_wave(y, h * 4u + b4, qt, nb_q);
    }
    __asm__ volatile(IE_ASM_WAIT_DS ::: "memory");
  }
}
#endif


/* Fused DFlash2 prepare conv (which=0) + Q8 quantization: grid (n / 256, T), block 256. */
KERNEL ie_df_conv_q8(const G float *a, G float *b, G u8 *oq, const G float *dyn, const G float *base,
                     u32 n, u32 gs, u32 as, u32 bs, u32 qstr, u32 ds) {
  const u32 c = wgid() * NT + tid(), t = tokid();
  if (c >= n) return;
  const u32 ng = n / gs;
  float acc = 0.0f;
  for (u32 o = 0; o < 2u && o <= t; o++) {
    const float x = a[(unsigned long)(t - o) * as + c];
    acc += base[o * n + c] * x;
    acc += dyn[(unsigned long)t * ds + o * ng + c / gs] * x;
  }
  if (b) b[(unsigned long)t * bs + c] = acc;
  quant_wave(acc, wgid() * 8u + (tid() >> 5), oq + (unsigned long)t * qstr, n >> 5);
}

/* Fused DFlash2 finish conv (which=1) + residual add + next RMSNorm + Q8 quant for dim == 2048: grid (1, T), block 256. */
KERNEL ie_df_conv_rn_q8(const G float *a, G float *h2, const G float *dyn, const G float *base, const G float *res,
                        const G float *nw, G float *xn, G u8 *xq, u32 gs, float eps,
                        u32 as, u32 hs, u32 ds, u32 rs, u32 xs, u32 qstr) {
  const u32 n = 2048u, nb = 64u;
  const u32 t = tokid(), w = tid() >> 5, l = lane(), ng = n / gs;
  float hv[8];
  float ss = 0.0f;
#pragma unroll
  for (u32 k = 0; k < 8u; k++) {
    const u32 c = (k * 8u + w) * 32u + l;
    float acc = 0.0f;
    for (u32 o = 0; o < 2u && o <= t; o++) {
      const float x = a[(unsigned long)(t - o) * as + c];
      acc += base[(2u + o) * n + c] * x;
      acc += dyn[(unsigned long)t * ds + (2u + o) * ng + c / gs] * x;
    }
    const float v = res[(unsigned long)t * rs + c] + acc;
    hv[k] = v;
    if (h2) h2[(unsigned long)t * hs + c] = v;
    ss += v * v;
  }
  const float r = 1.0f / __builtin_sqrtf(wg_sum(ss) / 2048.0f + eps);
  G float *xnt = xn ? xn + (unsigned long)t * xs : (G float *)0;
  G u8 *xqt = xq + (unsigned long)t * qstr;
#pragma unroll
  for (u32 k = 0; k < 8u; k++) {
    const u32 blk = k * 8u + w;
    const u32 c = blk * 32u + l;
    const float y = hv[k] * r * nw[c];
    if (xnt) xnt[c] = y;
    quant_wave(y, blk, xqt, nb);
  }
}


/* Copies in one launch (a tree verify's accept, src/hip.c): n entries of 3 u64 {src, dst, bytes} (bytes a multiple
 * of 4), a workgroup per entry. The entries must not overlap one another. */
KERNEL ie_copy_list(const G unsigned long *list, u32 n) {
  const u32 e = wgid();
  if (e >= n) return;
  const G u32 *src = (const G u32 *)list[3u * e];
  G u32 *dst = (G u32 *)list[3u * e + 1u];
  const unsigned long nw = list[3u * e + 2u] / 4u;
  for (unsigned long i = tid(); i < nw; i += NT) dst[i] = src[i];
}

/* a = silu(a) * b */
/* a = silu(a) * b. n is a multiple of 32, so a wave is one whole block (or
 * none). If q is not NULL, also write the Q8 copy of the result. */
/* cl > 0 (ricursive): the gate is clamped above, up on both sides */
KERNEL ie_swiglu(G float *a, const G float *b, u32 n, G u8 *q, u32 as, u32 qs, float cl) {
  a = TOK(a, as), b = TOKC(b, as), q = TOK(q, qs);
#ifndef IE_MEGA
  const int skip_f32 = (n >> 31) != 0u;
  n &= 0x7FFFFFFFu;
#endif
  const u32 i = wgid() * NT + tid();
#ifdef IE_DBG_SKIP_SWIGLU
  return; /* debug: time a verify without this kernel's work (wrong outputs) */
#endif
  if (i >= n) return; /* whole waves leave together */
  float g = a[i], u = b[i];
  if (cl > 0.0f) {
    if (g > cl) g = cl;
    if (u > cl) u = cl;
    else if (u < -cl) u = -cl;
  }
  const float v = g / (1.0f + __builtin_expf(-g)) * u;
#ifdef IE_MEGA
  a[i] = v;
#else
  if (!skip_f32 || !q) a[i] = v;
#endif
  if (q) quant_wave(v, i >> 5, q, n >> 5);
}

/* ricursive value residual: b = c + (a - c) * sigmoid(lam), q: the Q8 copy */
KERNEL ie_vres(G float *b, const G float *a, const G float *c, u32 n, G u8 *q, u32 bs, u32 as, u32 cs, u32 qs,
               float lam) {
  b = TOK(b, bs), a = TOKC(a, as), c = TOKC(c, cs), q = TOK(q, qs);
  const u32 i = wgid() * NT + tid();
  if (i >= n) return;
  const float s = 1.0f / (1.0f + __builtin_expf(-lam));
  const float v = c[i] + (a[i] - c[i]) * s;
  b[i] = v;
  if (q) quant_wave(v, i >> 5, q, n >> 5);
}

/* ricursive attention gate: a *= sigmoid(b), q: the Q8 copy of a */
KERNEL ie_gate(G float *a, const G float *b, u32 n, G u8 *q, u32 as, u32 bs, u32 qs) {
  a = TOK(a, as), b = TOKC(b, bs), q = TOK(q, qs);
  const u32 i = wgid() * NT + tid();
  if (i >= n) return;
  const float v = a[i] * (1.0f / (1.0f + __builtin_expf(-b[i])));
  a[i] = v;
  if (q) quant_wave(v, i >> 5, q, n >> 5);
}

/* RoPE in place: nh heads of hd; cs/sn: the tables of this position.
 * neox = 0: pairs (2i, 2i+1) (llama); 1: pairs (i, i + hd/2) (qwen2). */
KERNEL ie_rope(G float *x, const G float *cs, const G float *sn, u32 nh, u32 hd, u32 neox) {
  const u32 h2 = hd >> 1, k = wgid() * NT + tid();
  if (k >= nh * h2) return;
  const u32 h = k / h2, i = k % h2;
  G float *v = x + h * hd;
  const u32 i0 = neox ? i : 2u * i, i1 = neox ? i + h2 : 2u * i + 1u;
  const float a = v[i0], b = v[i1];
  v[i0] = a * cs[i] - b * sn[i];
  v[i1] = a * sn[i] + b * cs[i];
}

/* RoPE of q (nq heads) and k (nkv heads) in place, then k and v into the
 * caches kc/vc (already offset to this layer and position). Threads
 * 0 .. (nq+nkv)*h2 - 1 rotate one pair each (a k pair also writes kc); the
 * next kvd threads copy v. */
KERNEL ie_rope_kv(G float *q, G float *k, const G float *v, G kvt *kc, G kvt *vc, const G float *cs,
                  const G float *sn, u32 nq, u32 nkv, u32 hd, u32 neox) {
  const u32 h2 = hd >> 1, t = wgid() * NT + tid(), nrot = (nq + nkv) * h2;
  if (t < nrot) {
    const int is_k = t >= nq * h2;
    const u32 u = is_k ? t - nq * h2 : t, h = u / h2, i = u % h2;
    G float *x = (is_k ? k : q) + h * hd;
    const u32 i0 = neox ? i : 2u * i, i1 = neox ? i + h2 : 2u * i + 1u;
    const float a = x[i0], b = x[i1];
    const float r0 = a * cs[i] - b * sn[i], r1 = a * sn[i] + b * cs[i];
    x[i0] = r0;
    x[i1] = r1;
    if (is_k) {
      kc[h * hd + i0] = r0;
      kc[h * hd + i1] = r1;
    }
  } else if (t < nrot + nkv * hd) {
    vc[t - nrot] = v[t - nrot];
  }
}

/* Store k and v (n floats each) into the caches at kc/vc (already offset to
 * the row of this layer and position). */
KERNEL ie_kv_store(const G float *k, const G float *v, G kvt *kc, G kvt *vc, u32 n) {
  const u32 i = wgid() * NT + tid();
  if (i < n) {
    kc[i] = k[i];
    vc[i] = v[i];
  }
}

/* --------------------------------------------------------------- attention */

#if !defined(IE_KV_F32) && !defined(IE_KV_QUANT)
KERNEL ie_kv_f16(void) {} /* marker: the KV cache is fp16 */
#endif
#ifdef IE_KV_Q8
KERNEL ie_kv_q8(void) {} /* marker: the KV cache is q8_0 (see KVROWP) */
#endif
#ifdef IE_KV_Q4
KERNEL ie_kv_q4(void) {} /* marker: the KV cache is 4 bit (see KVROWP) */
#endif

/* One decode token. One workgroup per query head h (GQA: KV head h / grp).
 * kc, vc: the caches of this layer, [n_ctx][n_kv * hd]. sc: scores
 * [n_head][n_ctx]. Positions 0..pos. */
static inline float sigmoidf(float x) { return 1.0f / (1.0f + __builtin_expf(-x)); }

KERNEL ie_attn(const G float *q, const G kvt *kc, const G kvt *vc, G float *sc, G float *out, u32 pos,
               u32 n_ctx, u32 hd, u32 n_head, u32 n_kv, G u8 *oq, const G float *gate, u32 gstride) {
  const u32 h = wgid(), kh = h / (n_head / n_kv), kvd = n_kv * hd;
  const G float *qh = q + h * hd;
  G float *s = sc + h * n_ctx;
  const float scale = 1.0f / __builtin_sqrtf((float)hd);
  float mx = -__builtin_inff();
  for (u32 p = tid(); p <= pos; p += NT) {
    kvrow_t k = KVROWP(kc, p, kh);
    float d = 0.0f;
    for (u32 i = 0; i < hd; i++) d += qh[i] * KVAT(k, i);
    d *= scale;
    s[p] = d;
    mx = __builtin_fmaxf(mx, d);
  }
  mx = wg_max(mx);
  float sum = 0.0f;
  for (u32 p = tid(); p <= pos; p += NT) {
    const float e = __builtin_expf(s[p] - mx);
    s[p] = e;
    sum += e;
  }
  sum = wg_sum(sum); /* has a barrier: the scores are visible to all threads */
  const float inv = 1.0f / sum;
  for (u32 i = tid(); i < hd; i += NT) {
    float acc = 0.0f;
    for (u32 p = 0; p <= pos; p++) acc += s[p] * KVAT(KVROWP(vc, p, kh), i);
    float o = acc * inv;
    if (gate) o = o * sigmoidf(gate[h * gstride + i]);
#ifdef IE_MEGA
    out[h * hd + i] = o;
#else
    if (out) out[h * hd + i] = o;
#endif
    /* fused quantize: only when hd is a multiple of 32 and hd <= 256 (the
     * graph checks it), so the waves with i < hd hold whole blocks */
    if (oq) quant_wave(o, (h * hd + i) >> 5, oq, (n_head * hd) >> 5);
  }
}

/* Attention for one decode token, split over positions (flash decoding).
 * Workgroup g = h * nsplit + s: query head h (KV head h / (n_head / n_kv)),
 * positions s*ch .. min(s*ch + ch, pos + 1) - 1. Wave w does the positions
 * s*ch + w, + 8, ...: the 32 lanes compute q.k (lane l holds the elements
 * l, l + 32, ... of hd), then an online softmax update of (m, l, o[hd]).
 * The 8 waves merge in LDS and the workgroup writes (m, l, o) to part. The
 * last workgroup of head h (atomic count[h]) merges the nsplit partial
 * results, writes out = o / l and, if oq, its Q8 copy (hd % 32 == 0), and
 * sets count[h] back to 0 for the next layer. hd <= 256. */
static LDS float at_m[8], at_l[8];
static LDS float at_o[8][256];
static LDS u32 at_last;
static inline void attn_split_body(const G float *q, const G kvt *kc, const G kvt *vc, G float *part, G float *out,
                                   u32 pos, u32 hd, u32 n_head, u32 n_kv, u32 nsplit, u32 ch, G u32 *count, G u8 *oq,
                                   const G float *gate, u32 gstride, u32 h, u32 s) {
  const u32 kh = h / (n_head / n_kv), kvd = n_kv * hd;
  const u32 w = tid() >> 5, l = lane();
  const float scale = 1.0f / __builtin_sqrtf((float)hd);
  float qv[8], acc[8];
  for (u32 j = 0; j < 8u; j++) {
    const u32 i = l + 32u * j;
    qv[j] = i < hd ? q[h * hd + i] : 0.0f;
    acc[j] = 0.0f;
  }
  float m = -__builtin_inff(), sum = 0.0f;
  const u32 p0 = s * ch, p1 = p0 + ch < pos + 1u ? p0 + ch : pos + 1u;
  for (u32 p = p0 + w; p < p1; p += 8u) {
    kvrow_t k = KVROWP(kc, p, kh);
    kvrow_t v = KVROWP(vc, p, kh);
    float d = 0.0f;
    for (u32 j = 0; j < 8u; j++)
      if (l + 32u * j < hd) d += qv[j] * KVAT(k, l + 32u * j);
    d = wave_sum_all(d);
    d *= scale;
    const float mn = __builtin_fmaxf(m, d), c = __builtin_expf(m - mn), e = __builtin_expf(d - mn);
    sum = sum * c + e;
    for (u32 j = 0; j < 8u; j++)
      if (l + 32u * j < hd) acc[j] = acc[j] * c + e * KVAT(v, l + 32u * j);
    m = mn;
  }
  /* merge the 8 waves (a wave without positions has m = -inf, sum = 0) */
  if (l == 0u) at_m[w] = m, at_l[w] = sum;
  for (u32 j = 0; j < 8u; j++)
    if (l + 32u * j < hd) at_o[w][l + 32u * j] = acc[j];
  barrier();
  float M = at_m[0];
  for (u32 x = 1; x < 8u; x++) M = __builtin_fmaxf(M, at_m[x]);
  G float *pp = part + (unsigned long)(h * nsplit + s) * (hd + 2u);
  if (tid() < hd) {
    float o = 0.0f;
    for (u32 x = 0; x < 8u; x++) o += at_o[x][tid()] * __builtin_expf(at_m[x] - M);
    pp[2u + tid()] = o;
  }
  if (tid() == 0u) {
    float L = 0.0f;
    for (u32 x = 0; x < 8u; x++) L += at_l[x] * __builtin_expf(at_m[x] - M);
    pp[0] = M;
    pp[1] = L;
  }
  /* every wave makes its stores visible to the device before the count */
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
  barrier();
  if (tid() == 0u) at_last = __scoped_atomic_fetch_add(&count[h], 1u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE) == nsplit - 1u;
  barrier();
  if (!at_last) return;
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
  /* merge: the whole workgroup finds M2 = max m_t and L2 = sum l_t w_t, with
   * the weight w_t = exp(m_t - M2) of split t computed once and written over
   * m_t in part (not in LDS: the megakernel needs little LDS) */
  G float *ph = part + (unsigned long)h * nsplit * (hd + 2u);
  float mv = -__builtin_inff();
  for (u32 t = tid(); t < nsplit; t += NT) mv = __builtin_fmaxf(mv, ph[t * (hd + 2u)]);
  const float M2 = wg_max(mv); /* its barrier: every m_t is read before a w_t is written */
  float lv = 0.0f;
  for (u32 t = tid(); t < nsplit; t += NT) {
    const float wt = __builtin_expf(ph[t * (hd + 2u)] - M2);
    ph[t * (hd + 2u)] = wt;
    lv += ph[t * (hd + 2u) + 1u] * wt;
  }
  const float L2 = wg_sum(lv); /* its barrier also makes the w_t visible to the workgroup */
  if (tid() < hd) { /* hd % 32 == 0 when oq is set: whole waves */
    float o = 0.0f;
    for (u32 t = 0; t < nsplit; t++) o += ph[t * (hd + 2u) + 2u + tid()] * ph[t * (hd + 2u)];
    o = o / L2;
    if (gate) o = o * sigmoidf(gate[h * gstride + tid()]); /* qwen35: the output gate */
#ifdef IE_MEGA
    out[h * hd + tid()] = o;
#else
    if (out) out[h * hd + tid()] = o;
#endif
    if (oq) quant_wave(o, (h * hd + tid()) >> 5, oq, (n_head * hd) >> 5);
  }
  if (tid() == 0u) count[h] = 0u;
}
KERNEL ie_attn_split(const G float *q, const G kvt *kc, const G kvt *vc, G float *part, G float *out, u32 pos,
                     u32 hd, u32 n_head, u32 n_kv, u32 nsplit, u32 ch, G u32 *count, G u8 *oq, const G float *gate,
                     u32 gstride) {
  attn_split_body(q, kc, vc, part, out, pos, hd, n_head, n_kv, nsplit, ch, count, oq, gate, gstride, wgid() / nsplit,
                  wgid() % nsplit);
}

/* ie_attn_split for T tokens in one launch (speculative verify; grid y =
 * token j at position pos + j): per token the splits, the arithmetic and the
 * merge of ie_attn_split at that position (bitwise equal). ch: ie_att_ch. Grid x: n_head *
 * smax (smax: the splits of the last token); a workgroup past the splits of
 * its token returns at once. Per token: its part area (pstride floats), its
 * counters (n_head) and the byte strides of q, out, oq and gate. */
KERNEL ie_attn_split_t(const G float *q, const G kvt *kc, const G kvt *vc, G float *part, G float *out, u32 pos,
                       u32 hd, u32 n_head, u32 n_kv, u32 smax, u32 ch, G u32 *count, G u8 *oq, const G float *gate,
                       u32 gstride, u32 qst, u32 ost, u32 oqst, u32 gst, u32 pstride) {
  const u32 j = tokid(), pj = pos + j;
  const u32 nsplit = (pj + ch) / ch; /* ie_att_nsplit (src/model.h): ch does not depend on the position */
  const u32 h = wgid() / smax, s = wgid() % smax;
  if (s >= nsplit) return;
  attn_split_body((const G float *)((const G u8 *)q + (unsigned long)j * qst), kc, vc, part + (unsigned long)j * pstride,
#ifdef IE_MEGA
                  (G float *)((G u8 *)out + (unsigned long)j * ost),
#else
                  out ? (G float *)((G u8 *)out + (unsigned long)j * ost) : out,
#endif
                  pj, hd, n_head, n_kv, nsplit, ch, count + j * n_head,
                  oq ? oq + (unsigned long)j * oqst : oq, gate ? (const G float *)((const G u8 *)gate + (unsigned long)j * gst) : gate,
                  gstride, h, s);
}

#if defined(IE_KV_Q8) && !defined(IE_MEGA)
/* ie_attn_split_t with the loads issued early (ie_attn_split_tp, q8_0 KV, ch <= 32): attn_split_body_pf is
 * attn_split_body with the K and V bytes (and their scales) of all of the wave's positions (4 for ch = 32) loaded
 * before the first dot product, and the final merge reading 8 splits ahead. The arithmetic is the same: the same
 * products and sums in the same order (a value is (float)int8 * (float)scale, the dot adds the terms j = 0 .. 7 in
 * order, then the wave sum, the online softmax update per position), only the loads come earlier, so each of the 4
 * positions no longer waits for the one before it to finish. */
#define ASP_IT 4u
static inline float asp_q(i8 b, f16 sc) { return (float)b * (float)sc; } /* as kvq_1 */
static inline void attn_split_body_pf(const G float *q, const G kvt *kc, const G kvt *vc, G float *part, G float *out,
                                      u32 pos, u32 hd, u32 n_head, u32 n_kv, u32 nsplit, u32 ch, G u32 *count, G u8 *oq,
                                      const G float *gate, u32 gstride, u32 h, u32 s) {
  const u32 kh = h / (n_head / n_kv), kvd = n_kv * hd;
  const u32 w = tid() >> 5, l = lane();
  const float scale = 1.0f / __builtin_sqrtf((float)hd);
  float qv[8], acc[8];
  for (u32 j = 0; j < 8u; j++) {
    const u32 i = l + 32u * j;
    qv[j] = i < hd ? q[h * hd + i] : 0.0f;
    acc[j] = 0.0f;
  }
  float m = -__builtin_inff(), sum = 0.0f;
  const u32 p0 = s * ch, p1 = p0 + ch < pos + 1u ? p0 + ch : pos + 1u;
  i8 kb[ASP_IT][8], vb[ASP_IT][8];
  f16 ks[ASP_IT][8], vs[ASP_IT][8];
#pragma unroll
  for (u32 it = 0; it < ASP_IT; it++) {
    const u32 p = p0 + w + 8u * it;
    if (p < p1) {
      kvrow_t k = KVROWP(kc, p, kh);
      kvrow_t v = KVROWP(vc, p, kh);
#pragma unroll
      for (u32 j = 0; j < 8u; j++)
        if (l + 32u * j < hd) {
          kb[it][j] = ((const G i8 *)k)[l + 32u * j];
          ks[it][j] = ((const G f16 *)(k + hd))[j];
          vb[it][j] = ((const G i8 *)v)[l + 32u * j];
          vs[it][j] = ((const G f16 *)(v + hd))[j];
        }
    }
  }
#pragma unroll
  for (u32 it = 0; it < ASP_IT; it++) {
    const u32 p = p0 + w + 8u * it;
    if (p < p1) {
      float d = 0.0f;
#pragma unroll
      for (u32 j = 0; j < 8u; j++)
        if (l + 32u * j < hd) d += qv[j] * asp_q(kb[it][j], ks[it][j]);
      d = wave_sum_all(d);
      d *= scale;
      const float mn = __builtin_fmaxf(m, d), c = __builtin_expf(m - mn), e = __builtin_expf(d - mn);
      sum = sum * c + e;
#pragma unroll
      for (u32 j = 0; j < 8u; j++)
        if (l + 32u * j < hd) acc[j] = acc[j] * c + e * asp_q(vb[it][j], vs[it][j]);
      m = mn;
    }
  }
  /* merge the 8 waves (a wave without positions has m = -inf, sum = 0) */
  if (l == 0u) at_m[w] = m, at_l[w] = sum;
  for (u32 j = 0; j < 8u; j++)
    if (l + 32u * j < hd) at_o[w][l + 32u * j] = acc[j];
  barrier();
  float M = at_m[0];
  for (u32 x = 1; x < 8u; x++) M = __builtin_fmaxf(M, at_m[x]);
  G float *pp = part + (unsigned long)(h * nsplit + s) * (hd + 2u);
  if (tid() < hd) {
    float o = 0.0f;
    for (u32 x = 0; x < 8u; x++) o += at_o[x][tid()] * __builtin_expf(at_m[x] - M);
    pp[2u + tid()] = o;
  }
  if (tid() == 0u) {
    float L = 0.0f;
    for (u32 x = 0; x < 8u; x++) L += at_l[x] * __builtin_expf(at_m[x] - M);
    pp[0] = M;
    pp[1] = L;
  }
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
  barrier();
  if (tid() == 0u) at_last = __scoped_atomic_fetch_add(&count[h], 1u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE) == nsplit - 1u;
  barrier();
  if (!at_last) return;
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
  G float *ph = part + (unsigned long)h * nsplit * (hd + 2u);
  float mv = -__builtin_inff();
  for (u32 t = tid(); t < nsplit; t += NT) mv = __builtin_fmaxf(mv, ph[t * (hd + 2u)]);
  const float M2 = wg_max(mv);
  float lv = 0.0f;
  for (u32 t = tid(); t < nsplit; t += NT) {
    const float wt = __builtin_expf(ph[t * (hd + 2u)] - M2);
    ph[t * (hd + 2u)] = wt;
    lv += ph[t * (hd + 2u) + 1u] * wt;
  }
  const float L2 = wg_sum(lv);
  if (tid() < hd) {
    float o = 0.0f;
    for (u32 t0 = 0; t0 < nsplit; t0 += 8u) { /* the splits t0 .. t0 + 7 loaded together, summed in the order t */
      float xo[8], xw[8];
#pragma unroll
      for (u32 k = 0; k < 8u; k++)
        if (t0 + k < nsplit) xo[k] = ph[(t0 + k) * (hd + 2u) + 2u + tid()], xw[k] = ph[(t0 + k) * (hd + 2u)];
#pragma unroll
      for (u32 k = 0; k < 8u; k++)
        if (t0 + k < nsplit) o += xo[k] * xw[k];
    }
    o = o / L2;
    if (gate) o = o * sigmoidf(gate[h * gstride + tid()]);
    if (out) out[h * hd + tid()] = o;
    if (oq) quant_wave(o, (h * hd + tid()) >> 5, oq, (n_head * hd) >> 5);
  }
  if (tid() == 0u) count[h] = 0u;
}
/* ie_attn_split_t with attn_split_body_pf (IE_ATTN_SPLIT_P=0: ie_attn_split_t); ch <= 32 */
KERNEL ie_attn_split_tp(const G float *q, const G kvt *kc, const G kvt *vc, G float *part, G float *out, u32 pos,
                        u32 hd, u32 n_head, u32 n_kv, u32 smax, u32 ch, G u32 *count, G u8 *oq, const G float *gate,
                        u32 gstride, u32 qst, u32 ost, u32 oqst, u32 gst, u32 pstride) {
  const u32 j = tokid(), pj = pos + j;
  const u32 nsplit = (pj + ch) / ch;
  const u32 h = wgid() / smax, s = wgid() % smax;
  if (s >= nsplit) return;
  attn_split_body_pf((const G float *)((const G u8 *)q + (unsigned long)j * qst), kc, vc, part + (unsigned long)j * pstride,
                     out ? (G float *)((G u8 *)out + (unsigned long)j * ost) : out, pj, hd, n_head, n_kv, nsplit, ch, count + j * n_head,
                     oq ? oq + (unsigned long)j * oqst : oq, gate ? (const G float *)((const G u8 *)gate + (unsigned long)j * gst) : gate,
                     gstride, h, s);
}
#endif

/* Split attention with the K/V read once per KV head (ie_attn_kv): for T
 * tokens at positions pos .. pos + T - 1 and the G = n_head / n_kv query
 * heads of one KV head. Workgroup g = (kh * ngs + sg) * nb + b: KV head kh,
 * the splits sg * spw .. sg * spw + spw - 1 (split s: positions s*ch ..
 * s*ch + ch - 1, as ie_attn_split), pairs 8b .. 8b + 7 of the G * T
 * (query head, token) pairs of kh (pair i: token i / G, query head
 * kh * G + i % G). K and V go to LDS, 8 positions at a time (16-byte loads,
 * the next 8 positions in flight during the math); wave w does pair 8b + w.
 * Bitwise equal per (head, token) to attn_split_body at that position: wave
 * x of ie_attn_split does the positions s*ch + x, + 8, ... of split s; here
 * one wave keeps 8 streams x = 0 .. 7 with the same positions in the same
 * order and the same arithmetic, merges them in the order of the LDS merge
 * (x = 0 .. 7) and writes the split's (M, L, o) to the same place. A
 * workgroup does spw splits one after the other (the splits are not
 * changed; spw only sets the work per workgroup), then adds its number of
 * splits to count[j * n_head + h]; the workgroup that completes the count
 * merges the splits with all 256 threads, as attn_split_body (the same sums
 * in the same order, its loads issued 8 at a time). LDS: the K/V buffer also
 * holds the merge weights (16 KB in all). hd <= 256, hd % 4 == 0,
 * ch % 8 == 0, kc and vc 8-byte aligned. */
#define AKV_P 8u
#if defined(IE_MEGA) && !defined(IE_KV_F32)
/* The megakernel (16 KB of LDS for all its kernels): K and V stay fp16 in
 * LDS (8 KB, the same bytes as at_o: one kernel at a time per workgroup) and
 * become f32 when read (exact, so the arithmetic is the same); the weights
 * of the merge go over the m_t in part, as attn_split_body. */
#define akv_kv (*(LDSP kvt(*)[2][AKV_P][256]) & at_o[0][0])
typedef kv4 akv_r;
#define AKV_RAW(p, i) (((const G kv4 *)(p))[i])
#define AKV_ZERO ((kv4){0, 0, 0, 0})
#define AKV_AT(k, r, e) ((float)akv_kv[k][r][e])
#define AKV_WG 1
_Static_assert(sizeof(kvt[2][AKV_P][256]) <= sizeof(at_o), "akv_kv over at_o");
#else
static LDS float akv_kv[2][AKV_P][256]; /* K, V; in the merge: the weights of the splits (<= 4096) */
typedef f32x4 akv_r;
#define AKV_RAW(p, i) KV4(p, i)
#define AKV_ZERO ((f32x4){0.0f, 0.0f, 0.0f, 0.0f})
#define AKV_AT(k, r, e) (akv_kv[k][r][e])
#define AKV_WG 0
#endif
#ifdef IE_KV_QUANT
#define AKV_LD(cc, p, e4) KVLD4(cc, p, kh, e4)
#else
#define AKV_LD(cc, p, e4) AKV_RAW(cc, ((unsigned long)(p) * kvd + kh * hd) / 4u + (e4))
#endif
static LDS u32 akv_last[8];
KERNEL_CALL ie_attn_kv(const G float *q, const G kvt *kc, const G kvt *vc, G float *part, G float *out, u32 pos, u32 hd,
                  u32 n_head, u32 n_kv, u32 smax, u32 ch, G u32 *count, G u8 *oq, const G float *gate, u32 gstride, u32 qst,
                  u32 ost, u32 oqst, u32 gst, u32 pstride, u32 T, u32 nb, u32 spw) {
  const u32 grp = n_head / n_kv, kvd = n_kv * hd, ngs = (smax + spw - 1u) / spw;
  const u32 b = wgid() % nb, sg = (wgid() / nb) % ngs, kh = wgid() / (nb * ngs);
  const u32 w = tid() >> 5, l = lane();
  const u32 pi = 8u * b + w;                  /* this wave's pair */
  const u32 j = pi / grp, h = kh * grp + pi % grp;
  const u32 pj = pos + j, nsplit = (pj + ch) / ch; /* ie_att_nsplit for token j */
  const u32 s0 = sg * spw, s1 = s0 + spw < smax ? s0 + spw : smax;
  const int on = pi < grp * T && s0 < nsplit; /* wave-uniform: this pair has splits here */
  const u32 ndone = on ? (s1 < nsplit ? s1 : nsplit) - s0 : 0u; /* its splits in this workgroup */
  /* the workgroup's positions: up to the last token's */
  const u32 P0 = s0 * ch, PE = s1 * ch < pos + T ? s1 * ch : pos + T;
  if (P0 >= PE) return; /* no token has these splits (workgroup-uniform) */
  const float scale = 1.0f / __builtin_sqrtf((float)hd);
  const G float *qh = on ? (const G float *)((const G u8 *)q + (unsigned long)j * qst) + h * hd : q;
  float qv[8];
  for (u32 jj = 0; jj < 8u; jj++) {
    const u32 i = l + 32u * jj;
    qv[jj] = on && i < hd ? qh[i] : 0.0f;
  }
  float sm[8], ss[8], sa[8][8]; /* the 8 streams (the waves of ie_attn_split) of the current split */
  const u32 h4 = hd >> 2, n4 = AKV_P * h4; /* float4 per row, per pass (<= 512) */
  akv_r kr[2], vr[2];
#define AKV_LOAD(c)                                                                          \
  for (u32 u = 0; u < 2u; u++) {                                                             \
    const u32 i4 = tid() + NT * u, r = i4 / h4, e4 = i4 - r * h4;                           \
    kr[u] = vr[u] = AKV_ZERO;                                                                \
    if (i4 < n4 && (c) + r < PE) {                                                           \
      kr[u] = AKV_LD(kc, (c) + r, e4);                                                       \
      vr[u] = AKV_LD(vc, (c) + r, e4);                                                       \
    }                                                                                        \
  }
  AKV_LOAD(P0)
  for (u32 c = P0; c < PE; c += AKV_P) {
    const u32 s = c / ch, sp0 = s * ch, sp1 = sp0 + ch; /* the split of these 8 positions */
    if (c == sp0) /* a new split: new streams */
      for (u32 x = 0; x < 8u; x++) {
        sm[x] = -__builtin_inff(), ss[x] = 0.0f;
        for (u32 jj = 0; jj < 8u; jj++) sa[x][jj] = 0.0f;
      }
    for (u32 u = 0; u < 2u; u++) {
      const u32 i4 = tid() + NT * u, r = i4 / h4, e4 = i4 - r * h4;
      if (i4 < n4) {
        *(LDSP akv_r *)&akv_kv[0][r][4u * e4] = kr[u];
        *(LDSP akv_r *)&akv_kv[1][r][4u * e4] = vr[u];
      }
    }
    barrier();
    if (c + AKV_P < PE) { AKV_LOAD(c + AKV_P) }
    const int live = on && s < nsplit; /* this pair has split s */
    const u32 p1 = sp1 < pj + 1u ? sp1 : pj + 1u; /* this pair's end in split s */
    if (live)
#pragma unroll
      for (u32 r = 0; r < AKV_P; r++) {
        /* no branch: the 8 streams are independent, so their math can
         * interleave; a position past this pair's end keeps the old state */
        const u32 p = c + r, x = r; /* stream (p - sp0) % 8; c - sp0 is a multiple of 8 */
        const int ok = p < p1;
        float d = 0.0f;
        for (u32 jj = 0; jj < 8u; jj++)
          if (l + 32u * jj < hd) d += qv[jj] * AKV_AT(0, r, l + 32u * jj);
        d = wave_sum_all(d);
        d *= scale;
        const float mn = __builtin_fmaxf(sm[x], d), cc = __builtin_expf(sm[x] - mn), e = __builtin_expf(d - mn);
        const float s2 = ss[x] * cc + e;
        ss[x] = ok ? s2 : ss[x];
        for (u32 jj = 0; jj < 8u; jj++)
          if (l + 32u * jj < hd) {
            const float a2 = sa[x][jj] * cc + e * AKV_AT(1, r, l + 32u * jj);
            sa[x][jj] = ok ? a2 : sa[x][jj];
          }
        sm[x] = ok ? mn : sm[x];
      }
    barrier();
    /* the end of split s (for this workgroup): merge the 8 streams as the LDS
     * merge of attn_split_body and write the split's (M, L, o) */
    if (live && (c + AKV_P >= sp1 || c + AKV_P >= PE)) {
      float M = sm[0];
      for (u32 x = 1; x < 8u; x++) M = __builtin_fmaxf(M, sm[x]);
      G float *pp = part + (unsigned long)j * pstride + (unsigned long)(h * nsplit + s) * (hd + 2u);
      for (u32 jj = 0; jj < 8u; jj++) {
        const u32 i = l + 32u * jj;
        if (i < hd) {
          float o = 0.0f;
          for (u32 x = 0; x < 8u; x++) o += sa[x][jj] * __builtin_expf(sm[x] - M);
          pp[2u + i] = o;
        }
      }
      if (l == 0u) {
        float L = 0.0f;
        for (u32 x = 0; x < 8u; x++) L += ss[x] * __builtin_expf(sm[x] - M);
        pp[0] = M;
        pp[1] = L;
      }
    }
  }
#undef AKV_LOAD
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
  barrier();
  if (l == 0u)
    akv_last[w] = ndone ? __scoped_atomic_fetch_add(&count[j * n_head + h], ndone, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE) + ndone == nsplit : 0u;
  barrier();
  /* the merges this workgroup completed (all 256 threads, as attn_split_body) */
#if AKV_WG
#define WV(t) ph[(t) * (hd + 2u)] /* the weights over the m_t (the megakernel) */
#else
  LDSP float *wv = &akv_kv[0][0][0]; /* the weights of the splits (the K/V buffer is free now) */
#define WV(t) wv[t]
#endif
  for (u32 x = 0; x < 8u; x++) {
    if (!akv_last[x]) continue;
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
    const u32 px = 8u * b + x, jx = px / grp, hx = kh * grp + px % grp, ns = (pos + jx + ch) / ch;
    G float *ph = part + (unsigned long)jx * pstride + (unsigned long)hx * ns * (hd + 2u);
    float mv = -__builtin_inff();
    for (u32 t = tid(); t < ns; t += NT) mv = __builtin_fmaxf(mv, ph[t * (hd + 2u)]);
    const float M2 = wg_max(mv);
    float lv = 0.0f;
    for (u32 t = tid(); t < ns; t += NT) {
      const float wt = __builtin_expf(ph[t * (hd + 2u)] - M2);
      WV(t) = wt;
      lv += ph[t * (hd + 2u) + 1u] * wt;
    }
    const float L2 = wg_sum(lv); /* its barrier also makes wv visible */
#ifdef IE_MEGA
    G float *ox = (G float *)((G u8 *)out + (unsigned long)jx * ost);
#else
    G float *ox = out ? (G float *)((G u8 *)out + (unsigned long)jx * ost) : out;
#endif
    G u8 *oqx = oq ? oq + (unsigned long)jx * oqst : oq;
    const G float *gx = gate ? (const G float *)((const G u8 *)gate + (unsigned long)jx * gst) : gate;
    if (tid() < hd) {
      float o = 0.0f;
      u32 t = 0;
      for (; t + 8u <= ns; t += 8u) { /* 8 loads in flight; the sum in the order t = 0, 1, ... */
        float pv[8];
        for (u32 u = 0; u < 8u; u++) pv[u] = ph[(t + u) * (hd + 2u) + 2u + tid()];
        for (u32 u = 0; u < 8u; u++) o += pv[u] * WV(t + u);
      }
      for (; t < ns; t++) o += ph[t * (hd + 2u) + 2u + tid()] * WV(t);
      o = o / L2;
      if (gx) o = o * sigmoidf(gx[hx * gstride + tid()]);
#ifdef IE_MEGA
      ox[hx * hd + tid()] = o;
#else
      if (ox) ox[hx * hd + tid()] = o;
#endif
      if (oqx) quant_wave(o, (hx * hd + tid()) >> 5, oqx, (n_head * hd) >> 5);
    }
    if (tid() == 0u) count[jx * n_head + hx] = 0u;
    barrier(); /* wv is used again by the next merge */
  }
}
#undef WV

/* Split attention for long contexts with fp16 WMMA (ie_attn_long), hd == 256.
 * Workgroup (sg, kh, pg) = split sg (positions 128 sg .. 128 sg + 127), KV head
 * kh, pairs 16 pg .. 16 pg + 15 of the grp * T (token, query head) pairs of kh
 * (pair i: token i / grp at position pos + i / grp, query head kh * grp + i %
 * grp). Wave w owns the 16 keys 128 sg + 16 w .. + 15:
 *   S^T = K Q^T      keys x pairs, 16 WMMA steps (K from global memory straight into the
 *                    A operand, Q from LDS), Q = Qhi + Qlo (fp16 pair of the scaled f32 q)
 *   softmax          max and sum over the 128 keys of the split through LDS, P = exp(S - M)
 *   O = P V          the wave's 32 columns of the output (V slice through a private
 *                    LDS transpose), P = Phi + Plo
 * K and V are exact fp16 and every product is exact in f32, so the sums are f32-accurate. All the
 * arithmetic of a pair (token, head) depends only on that pair's data and position: a token gives the
 * same result alone (T = 1) or inside a verify chunk. The split's (M, L, o) go to part (AL_PSZ floats per
 * split, o 16-byte aligned). The splits are merged in two levels: groups of AL_G consecutive splits, then
 * the groups (the weights exp(M_t - M2), the sums over t in the order t = 0, 1, ...). The workgroup that
 * completes a group (atomic gcount) merges it and writes the group's (M, L, o) after the splits of the
 * pair; the one that completes the groups (atomic count) merges them into the output. One wave per pair.
 * Needs T <= 16, grp <= 8, pstride a multiple of 4, part 16-byte aligned, and room for
 * n_head * (ns + ng + 1) * AL_PSZ floats per token (ns splits, ng groups). */
#if !defined(IE_MEGA) && !defined(IE_KV_F32)
/* q8_0 KV: the V^T hi and lo planes of a tile go through one plane of scratch in turn (AL_V1P, default 1), the same
 * WMMAs in the same order: 17.6 KB of LDS instead of 26, 3 workgroups per WGP instead of 2 */
#ifndef AL_V1P
#ifdef IE_KV_Q8
#define AL_V1P 1
#else
#define AL_V1P 0
#endif
#endif
#if defined(IE_KV_QUANT) && !AL_V1P
#define AL_SCP 2u /* q8_0, 4 bit: the V values are dequantized to f32 and split into an fp16 hi and lo plane */
#else
#define AL_SCP 1u
#endif
#ifndef AL_DBG
#define AL_DBG 0 /* bench experiments: 1 no merge, 2 no V and PV, 4 no QK */
#endif
#define AL_CH 128u  /* positions per split */
#ifndef AL_G
#define AL_G 8u     /* splits per group of the first merge level */
#endif
#ifndef AL_QS_PAD
#define AL_QS_PAD 8u
#endif
#define AL_QS (256u + AL_QS_PAD)  /* LDS row stride of Q hi and lo (halves) */
#define AL_PS 136u  /* LDS row stride of P hi and lo (halves) */
/* the quantized caches (two V^T planes): 16, unpadded, so that the LDS (26 KB, was 34) lets 2 workgroups share a WGP:
 * q8 KV at 27K positions 3-4% faster for 1 to 6 tokens, outputs bitwise the same (tools/attn_long_bench.py) */
#ifndef AL_SS_V
#ifdef IE_KV_QUANT
#define AL_SS_V 16u
#else
#define AL_SS_V 24u
#endif
#endif
#define AL_SS AL_SS_V   /* LDS row stride of the V^T scratch (halves) */
#define AL_PSZ 260u /* floats per partial: M, L, 2 unused, o[256] */
#define AL_OFF_PL (16u * AL_PS * 2u)         /* P lo, after P hi (bytes) */
#define AL_OFF_SC (2u * AL_OFF_PL)           /* the V^T scratch, 8 waves x 32 x AL_SS halves */
#define AL_BYTES (AL_OFF_SC + 8u * AL_SCP * 32u * AL_SS * 2u)
_Static_assert(AL_BYTES >= 2u * 16u * AL_QS * 2u, "al_lds holds Q hi and lo");
_Static_assert(AL_BYTES >= 8u * 1024u, "al_lds holds the merge staging");
static LDS u8 al_lds[AL_BYTES] __attribute__((aligned(16)));
static LDS float al_red[2][8 * 16];
static LDS u32 al_last[16];
#ifdef IE_KV_Q4
static inline float al_lo(u32 x) { return (float)__builtin_bit_cast(f16, (unsigned short)x); }         /* the fp16 d of a (d, m) pair */
static inline float al_hi(u32 x) { return (float)__builtin_bit_cast(f16, (unsigned short)(x >> 16)); } /* the fp16 m */
#endif
static inline u32 al_ns(u32 pj) { return pj / AL_CH + 1u; }          /* splits of the token at position pj */
static inline u32 al_ng(u32 ns) { return (ns + AL_G - 1u) / AL_G; }  /* groups of ns splits */
static inline float al_wave_max(float v) {
  for (u32 m = 16u; m >= 1u; m >>= 1) v = __builtin_fmaxf(v, shfl_xor_f(v, m));
  return v;
}
/* One wave sums n partials at ph (AL_PSZ floats apart): M2 = max M_t, w_t = exp(M_t - M2), L2 = sum l_t w_t, and
 * lane l holds the columns 4 l .. 4 l + 3 (a0) and 128 + 4 l .. (a1) of o2 = sum o_t w_t, all in the order t. */
static inline void al_msum(const G float *ph, u32 n, float *M2o, float *L2o, f32x4 *a0o, f32x4 *a1o) {
  const u32 l = lane();
  float mv = -__builtin_inff();
  for (u32 t = l; t < n; t += 32u) mv = __builtin_fmaxf(mv, ph[(unsigned long)t * AL_PSZ]);
  const float M2 = al_wave_max(mv);
  f32x4 a0 = (f32x4){0.0f, 0.0f, 0.0f, 0.0f}, a1 = a0;
  float L2 = 0.0f;
  for (u32 t0 = 0; t0 < n; t0 += 32u) {
    const u32 tl = t0 + l, nu = n - t0 < 32u ? n - t0 : 32u;
    const float wl = tl < n ? __builtin_expf(ph[(unsigned long)tl * AL_PSZ] - M2) : 0.0f;
    const float ll = tl < n ? ph[(unsigned long)tl * AL_PSZ + 1u] : 0.0f;
    u32 u = 0;
    for (; u + 8u <= nu; u += 8u) { /* 16 loads in flight, then the sums in the order t */
      f32x4 x0[8], x1[8];
#pragma unroll
      for (u32 k = 0; k < 8u; k++) {
        const G float *pt = ph + (unsigned long)(t0 + u + k) * AL_PSZ + 4u + 4u * l;
        x0[k] = *(const G f32x4 *)pt;
        x1[k] = *(const G f32x4 *)(pt + 128);
      }
#pragma unroll
      for (u32 k = 0; k < 8u; k++) {
        const float wt = I2F(__builtin_amdgcn_readlane(F2I(wl), (int)(u + k)));
        L2 += I2F(__builtin_amdgcn_readlane(F2I(ll), (int)(u + k))) * wt;
        a0 += x0[k] * wt;
        a1 += x1[k] * wt;
      }
    }
    for (; u < nu; u++) {
      const G float *pt = ph + (unsigned long)(t0 + u) * AL_PSZ + 4u + 4u * l;
      const f32x4 x0 = *(const G f32x4 *)pt, x1 = *(const G f32x4 *)(pt + 128);
      const float wt = I2F(__builtin_amdgcn_readlane(F2I(wl), (int)u));
      L2 += I2F(__builtin_amdgcn_readlane(F2I(ll), (int)u)) * wt;
      a0 += x0 * wt;
      a1 += x1 * wt;
    }
  }
  *M2o = M2, *L2o = L2, *a0o = a0, *a1o = a1;
}
/* out = o / L, times the gate, and its Q8 copy. ox: the head's 256 outputs, gxh: its gate (or NULL), blk0: its first
 * Q8 block. */
static inline void al_final(f32x4 a0, f32x4 a1, float L2, G float *ox, G u8 *oqx, const G float *gxh, u32 blk0, u32 nbq,
                            LDSP float *ob) {
  const u32 l = lane();
  /* lane l holds the columns 4 l .. 4 l + 3 and 128 + 4 l ..; the Q8 blocks need lane j = column 32 b + j */
  *(LDSP f32x4 *)(ob + 4u * l) = a0 / L2;
  *(LDSP f32x4 *)(ob + 128u + 4u * l) = a1 / L2;
  __asm__ volatile(IE_ASM_WAIT_DS ::: "memory");
#pragma unroll
  for (u32 i = 0; i < 8u; i++) {
    float o = ob[32u * i + l];
    if (gxh) o = o * sigmoidf(gxh[32u * i + l]);
    if (ox) ox[32u * i + l] = o;
    if (oqx) quant_wave(o, blk0 + i, oqx, nbq);
  }
  __asm__ volatile(IE_ASM_WAIT_DS ::: "memory");
}
#ifdef IE_KV_Q8
/* 8 int8 (the words w0, w1) times the fp16 scale s as an fp16 hi plane and an fp16 lo plane (hi + lo = the exact
 * product): the byte ^ 0x80 into the mantissa of 1024 (exact), minus 1152 (exact: the int8 value), hi = q s (one
 * rounding of the exact product, the same as the f32 product rounded to fp16), lo = q s - hi (one fma, exact: the same as
 * the f32 difference rounded to fp16). Bitwise the values of the scalar f32 route, in four packed ops per two values
 * instead of seven scalar ones (ie_attn_pl does the same for the prompt). */
typedef _Float16 al_h2 __attribute__((ext_vector_type(2)));
static inline void al_deq8(u32 w0, u32 w1, f16 s, h8 *hi, h8 *lo) {
  const u32 mg = 0x64646464u, x0 = w0 ^ 0x80808080u, x1 = w1 ^ 0x80808080u;
  const al_h2 sv = {s, s}, bias = {(f16)1152.0f, (f16)1152.0f};
  const al_h2 q0 = __builtin_bit_cast(al_h2, __builtin_amdgcn_perm(mg, x0, 0x04010400u)) - bias;
  const al_h2 q1 = __builtin_bit_cast(al_h2, __builtin_amdgcn_perm(mg, x0, 0x04030402u)) - bias;
  const al_h2 q2 = __builtin_bit_cast(al_h2, __builtin_amdgcn_perm(mg, x1, 0x04010400u)) - bias;
  const al_h2 q3 = __builtin_bit_cast(al_h2, __builtin_amdgcn_perm(mg, x1, 0x04030402u)) - bias;
  const al_h2 h0 = q0 * sv, h1 = q1 * sv, h2 = q2 * sv, h3 = q3 * sv;
  const al_h2 l0 = __builtin_elementwise_fma(q0, sv, -h0), l1 = __builtin_elementwise_fma(q1, sv, -h1),
              l2 = __builtin_elementwise_fma(q2, sv, -h2), l3 = __builtin_elementwise_fma(q3, sv, -h3);
  *hi = (h8){h0[0], h0[1], h1[0], h1[1], h2[0], h2[1], h3[0], h3[1]};
  *lo = (h8){l0[0], l0[1], l1[0], l1[1], l2[0], l2[1], l3[0], l3[1]};
}
#endif
#include "ie_attn_long_q8.inc"
#if !defined(IE_KV_QUANT)
#define AL_VDECL h8 vr[8][2];
#define AL_VLOAD                                                                                        \
  _Pragma("unroll") for (u32 kt = 0; kt < 8u; kt++) if (c0 + 16u * kt < kend && !(AL_DBG & 2)) {          \
    const unsigned long row = c0 + 16u * kt + rl < kend ? c0 + 16u * kt + rl : kend - 1u;               \
    const G h8 *vp = (const G h8 *)(vc + (row * n_kv + kh) * 256ul + 32ul * w + 16ul * hl);             \
    vr[kt][0] = vp[0];                                                                                  \
    vr[kt][1] = vp[1];                                                                                  \
  }
#elif defined(IE_KV_Q8)
#define AL_VDECL                                                                                        \
  u32x4 vr[8];                                                                                          \
  f16 vsc[8];
#define AL_VLOAD                                                                                        \
  _Pragma("unroll") for (u32 kt = 0; kt < 8u; kt++) if (c0 + 16u * kt < kend && !(AL_DBG & 2)) {          \
    const unsigned long row = c0 + 16u * kt + rl < kend ? c0 + 16u * kt + rl : kend - 1u;               \
    const G u8 *rec = (const G u8 *)vc + (row * n_kv + kh) * 272ul;                                     \
    vr[kt] = *(const G u32x4 *)(rec + 32ul * w + 16ul * hl);                                            \
    vsc[kt] = ((const G f16 *)(rec + 256))[w];                                                          \
  }
#else
/* 4 bit: the 16 values (8 bytes) of columns 32 w + 16 hl .. of key row rl, and the (d, m) pair of the block w */
#define AL_VDECL                                                                                        \
  u32x2 vr[8];                                                                                          \
  u32 vdm[8];
#define AL_VLOAD                                                                                        \
  _Pragma("unroll") for (u32 kt = 0; kt < 8u; kt++) if (c0 + 16u * kt < kend && !(AL_DBG & 2)) {          \
    const unsigned long row = c0 + 16u * kt + rl < kend ? c0 + 16u * kt + rl : kend - 1u;               \
    const G u8 *rec = (const G u8 *)vc + (row * n_kv + kh) * 160ul;                                     \
    vr[kt] = *(const G u32x2 *)(rec + 16ul * w + 8ul * hl);                                              \
    vdm[kt] = *(const G u32 *)(rec + 128ul + 4ul * w);                                                   \
  }
#endif
/* early: load the V slice before the scores (more registers, but the V loads overlap the K loads and the scores:
 * for the launches with fewer workgroups than CUs); otherwise after the first barrier (fewer registers). Only the
 * time of the loads differs. */
/* tr (or NULL; f16 KV only): a tree verify (TR_*): token j is at position pos + its depth and sees the keys 0 .. pos
 * - 1 and, at the positions pos + d, the rows pos + (its ancestor at depth d). The tiles of 16 keys that reach pos are
 * computed once per token of the workgroup (S^T: that token's K rows; P V: its V rows) and each pair keeps its own
 * token's results, so every pair gets exactly the bits of a lone token at its position (ie_attn_long per token). */
#if !defined(IE_KV_QUANT)
static inline u32 al_trow(const G u8 *tr, u32 j, u32 key, u32 pos) {
  return key < pos || key - pos > tr[TR_DEP + j] ? key : pos + tr[TR_PATH + 16u * j + (key - pos)];
}
#endif
static inline __attribute__((always_inline)) void al_body(const G float *q, const G kvt *kc, const G kvt *vc, G float *part, G float *out, u32 pos, u32 n_head,
                    u32 n_kv, u32 T, u32 npg, G u32 *count, G u32 *gcount, u32 gmax, G u8 *oq, const G float *gate,
                    u32 gstride, u32 qst, u32 ost, u32 oqst, u32 gst, u32 pstride, const int early, const G u8 *tr) {
#ifdef IE_KV_Q4
  tr = (const G u8 *)0; /* (the host does not ask for a tree with a 4-bit KV cache) */
#endif
#define AL_DJ(j) (tr ? (u32)tr[TR_DEP + (j)] : (j))
  const u32 grp = n_head / n_kv;
  /* One pair group per workgroup. Tried 2026-11-04: one workgroup looping over every pair group with its K and V kept
   * in registers (a verify of 6 tokens has 3 groups and reads the KV 3 times): 231-256 registers (spills without
   * them), 309 against 270 us at 27K positions. */
  const u32 wbeg = __builtin_amdgcn_readfirstlane(npg >> 5);
  npg = __builtin_amdgcn_readfirstlane(npg & 31u);
  const u32 wskip = __builtin_amdgcn_readfirstlane(wbeg >= 256u ? wbeg / AL_CH - 1u : 0u);
  const u32 pg = __builtin_amdgcn_readfirstlane(wgid() % npg);
  const u32 kh = __builtin_amdgcn_readfirstlane((wgid() / npg) % n_kv);
  const u32 sg = __builtin_amdgcn_readfirstlane(wgid() / (npg * n_kv));
  const u32 psg = __builtin_amdgcn_readfirstlane(sg ? sg + wskip : 0u);
  const u32 w = tid() >> 5, l = lane(), hl = l >> 4, rl = l & 15u;
  const u32 npair = __builtin_amdgcn_readfirstlane(grp * T);
  const u32 kend = __builtin_amdgcn_readfirstlane(pos + (tr ? (u32)tr[368] : T)); /* keys 0 .. kend - 1 exist */
  const u32 c0 = __builtin_amdgcn_readfirstlane(psg * AL_CH);
  if (c0 >= kend) return; /* workgroup-uniform */
  const v8f zero = (v8f)(0.0f);
  const unsigned long pst = pstride;
  /* K (the A operand: key rl, dims 128 hl + 8 ks .. + 7 for the step ks) of the wave: loads first. Rows past
   * kend - 1 are replaced by the last row (their weights are 0) */
  const u32 kb = c0 + 16u * w;
  const int kon = kb < kend; /* wave-uniform */
#if !defined(IE_KV_QUANT)
  h8 kr[16];
#elif defined(IE_KV_Q8)
  u32x4 kq[8]; /* the int8 values of the 8 q8_0 blocks (dims 32 blk + 16 hl .. + 15) and the 8 fp16 block scales */
  u32x4 ksc4 = (u32x4)(0u);
#else
  u32x4 kq[4]; /* the nibbles of the dims 128 hl .. 128 hl + 127 of the key (one u32x4 per block of 32), and the (d, m) pairs */
  u32 kdm[4];
#endif
  if (kon) {
    const unsigned long row = kb + rl < kend ? kb + rl : kend - 1u;
#if !defined(IE_KV_QUANT)
    const G h8 *kp = (const G h8 *)(kc + (row * n_kv + kh) * 256ul + 128ul * hl);
#pragma unroll
    for (u32 ks = 0; ks < 16u; ks++) kr[ks] = kp[ks];
#elif defined(IE_KV_Q8)
    al_q8_kload(kc, row, n_kv, kh, hl, kq, &ksc4);
#else
    const G u8 *rec = (const G u8 *)kc + (row * n_kv + kh) * 160ul;
#pragma unroll
    for (u32 i = 0; i < 4u; i++) kq[i] = ((const G u32x4 *)(rec + 64ul * hl))[i];
#pragma unroll
    for (u32 i = 0; i < 4u; i++) kdm[i] = ((const G u32 *)(rec + 128ul + 16ul * hl))[i];
#endif
  }
  AL_VDECL
  if (early) {
    AL_VLOAD
  }
  /* this lane's column of S^T (pair 16 pg + rl) */
  const u32 ci = 16u * pg + rl;
  const int clive = ci < npair;
  const u32 cj = clive ? ci / grp : 0u, cpj = pos + AL_DJ(cj);
  const int cval = clive && c0 <= cpj; /* the pair has keys in this split */
  /* Q * (1 / 16) (exact) as fp16 hi + lo, rows of 256 halves (AL_QS apart), 16 pairs; dead pairs 0 */
  {
    const u32 r = tid() >> 4, d0 = 16u * (tid() & 15u), i = 16u * pg + r;
    h8 hi0 = (h8)(0.0f), hi1 = hi0, lo0 = hi0, lo1 = hi0;
    if (i < npair) {
      const u32 j = i / grp, h = kh * grp + i % grp;
      const G float *qp = (const G float *)((const G u8 *)q + (unsigned long)j * qst) + (unsigned long)h * 256ul + d0;
      f32x4 x[4];
#pragma unroll
      for (u32 u = 0; u < 4u; u++) x[u] = ((const G f32x4 *)qp)[u];
#pragma unroll
      for (u32 u = 0; u < 4u; u++)
#pragma unroll
        for (u32 e = 0; e < 4u; e++) {
          const float v = x[u][e] * 0.0625f;
          const f16 hv = (f16)v, lv = (f16)(v - (float)hv);
          if (u < 2u) hi0[4u * u + e] = hv, lo0[4u * u + e] = lv;
          else hi1[4u * (u - 2u) + e] = hv, lo1[4u * (u - 2u) + e] = lv;
        }
    }
    LDSP f16 *qh = (LDSP f16 *)al_lds, *ql = qh + 16u * AL_QS;
    *(LDSP h8 *)(qh + r * AL_QS + d0) = hi0;
    *(LDSP h8 *)(qh + r * AL_QS + d0 + 8u) = hi1;
    *(LDSP h8 *)(ql + r * AL_QS + d0) = lo0;
    *(LDSP h8 *)(ql + r * AL_QS + d0 + 8u) = lo1;
  }
  lbarrier();
  /* S^T: rows keys 8 hl + v of the tile, column pair rl */
  v8f s = zero;
#ifdef IE_KV_Q8
  if (kon && !(AL_DBG & 4)) {
    const LDSP f16 *qh = (const LDSP f16 *)al_lds, *ql = qh + 16u * AL_QS;
    s = al_q8_kqt(kc, kq, ksc4, qh, ql, tr, pos, kb, kend, pg, grp, T, cj, n_kv, kh, hl, rl);
  }
#else
#if !defined(IE_KV_QUANT)
  if (tr && kon && kb + 15u >= pos && !(AL_DBG & 4)) { /* a tile of the tree: once per token of the workgroup */
    const LDSP f16 *qh = (const LDSP f16 *)al_lds, *ql = qh + 16u * AL_QS;
    const u32 jlo = 16u * pg / grp, jhi = (16u * pg + 15u) / grp < T - 1u ? (16u * pg + 15u) / grp : T - 1u;
    for (u32 jj = jlo; jj <= jhi; jj++) {
      const unsigned long row = al_trow(tr, jj, kb + rl < kend ? kb + rl : kend - 1u, pos);
      const G h8 *kp = (const G h8 *)(kc + (row * n_kv + kh) * 256ul + 128ul * hl);
#pragma unroll
      for (u32 ks = 0; ks < 16u; ks++) kr[ks] = kp[ks];
      v8f sj = zero;
#pragma unroll
      for (u32 ks = 0; ks < 16u; ks++) {
        const h8 bh = *(const LDSP h8 *)(qh + rl * AL_QS + 128u * hl + 8u * ks);
        const h8 bl = *(const LDSP h8 *)(ql + rl * AL_QS + 128u * hl + 8u * ks);
        sj = IE_WMMA_F16(kr[ks], bh, sj);
        sj = IE_WMMA_F16(kr[ks], bl, sj);
      }
      if (cj == jj) s = sj; /* this lane's pair is of token jj */
    }
  } else
#endif
  if (kon && !(AL_DBG & 4)) {
    const LDSP f16 *qh = (const LDSP f16 *)al_lds, *ql = qh + 16u * AL_QS;
#pragma unroll
    for (u32 ks = 0; ks < 16u; ks++) {
      const h8 bh = *(const LDSP h8 *)(qh + rl * AL_QS + 128u * hl + 8u * ks);
      const h8 bl = *(const LDSP h8 *)(ql + rl * AL_QS + 128u * hl + 8u * ks);
#if !defined(IE_KV_QUANT)
      s = IE_WMMA_F16(kr[ks], bh, s);
      s = IE_WMMA_F16(kr[ks], bl, s);
#else
      h8 kh8, kl8; /* dequantized (exact in f32) and split into fp16 hi + lo */
      {
        const u32 kw = kq[ks >> 2][ks & 3u]; /* the 8 nibbles of the dims 8 ks .. 8 ks + 7 */
        const float kd = al_lo(kdm[ks >> 2]), km = al_hi(kdm[ks >> 2]);
#pragma unroll
        for (u32 e = 0; e < 8u; e++) {
          const float x = __builtin_fmaf((float)((kw >> (4u * e)) & 15u), kd, km);
          kh8[e] = (f16)x;
          kl8[e] = (f16)(x - (float)kh8[e]);
        }
      }
      s = IE_WMMA_F16(kh8, bh, s);
      s = IE_WMMA_F16(kh8, bl, s);
      if (!(AL_DBG & 8)) s = IE_WMMA_F16(kl8, bh, s);
#endif
    }
  }
#endif
  const u32 cmax = (wbeg && !sg) ? 63u : cpj;
  float sv[8], mx = -__builtin_inff();
#pragma unroll
  for (u32 v = 0; v < 8u; v++) {
    sv[v] = kb + 8u * hl + v <= cmax ? s[v] : -__builtin_inff();
    mx = __builtin_fmaxf(mx, sv[v]);
  }
  mx = __builtin_fmaxf(mx, I2F(xrow_i(F2I(mx)))); /* the 16 keys of the tile */
  if (hl == 0u) al_red[0][16u * w + rl] = mx;
  __asm__ volatile(IE_ASM_WAIT_DS ::: "memory"); /* all the Q reads of this wave are done */
  lbarrier();
  float M = al_red[0][rl];
#pragma unroll
  for (u32 x = 1; x < 8u; x++) M = __builtin_fmaxf(M, al_red[0][16u * x + rl]);
  /* the V slice of the wave (key rl, columns 32 w + 16 hl ..), loaded only now so that K and V are not in registers
   * together (fewer registers) */
  if (!early) {
    AL_VLOAD
  }
  /* P = exp(S - M) (0 for masked keys), the sum, P as fp16 hi + lo (A layout: pair rl, keys 8 hl .. + 7 of tile w) */
  h8 ph8, pl8;
  float ls = 0.0f;
#pragma unroll
  for (u32 v = 0; v < 8u; v++) {
    const float p = kb + 8u * hl + v <= cmax ? __builtin_expf(sv[v] - M) : 0.0f;
    ls += p;
    const f16 hv = (f16)p;
    ph8[v] = hv;
    pl8[v] = (f16)(p - (float)hv);
  }
  ls += I2F(xrow_i(F2I(ls)));
  if (hl == 0u) al_red[1][16u * w + rl] = ls;
  {
    LDSP f16 *pp = (LDSP f16 *)al_lds;
    *(LDSP h8 *)(pp + rl * AL_PS + 16u * w + 8u * hl) = ph8;
    *(LDSP h8 *)(pp + 16u * AL_PS + rl * AL_PS + 16u * w + 8u * hl) = pl8;
  }
  __asm__ volatile(IE_ASM_WAIT_DS ::: "memory");
  lbarrier();
  float L = al_red[1][rl];
#pragma unroll
  for (u32 x = 1; x < 8u; x++) L += al_red[1][16u * x + rl];
  /* O = P V for the wave's columns 32 w + 16 dt + rl: the V slice of each key tile through a private transpose */
  v8f acc[2] = {zero, zero};
  {
    LDSP f16 *sc = (LDSP f16 *)(al_lds + AL_OFF_SC) + w * (AL_SCP * 32u * AL_SS);
    const LDSP f16 *pp = (const LDSP f16 *)al_lds;
#pragma unroll
    for (u32 kt = 0; kt < 8u; kt++)
      if (c0 + 16u * kt < kend && !(AL_DBG & 2)) {
#if !defined(IE_KV_QUANT)
        if (tr && c0 + 16u * kt + 15u >= pos) { /* a tile of the tree: per token, its V rows; each row keeps its token's */
          const u32 jlo = 16u * pg / grp, jhi = (16u * pg + 15u) / grp < T - 1u ? (16u * pg + 15u) / grp : T - 1u;
          const v8f a0in = acc[0], a1in = acc[1];
          const h8 ah = *(const LDSP h8 *)(pp + rl * AL_PS + 16u * kt + 8u * hl);
          const h8 al = *(const LDSP h8 *)(pp + 16u * AL_PS + rl * AL_PS + 16u * kt + 8u * hl);
          for (u32 jj = jlo; jj <= jhi; jj++) {
            const unsigned long key = c0 + 16u * kt + rl < kend ? c0 + 16u * kt + rl : kend - 1u;
            const unsigned long row = al_trow(tr, jj, (u32)key, pos);
            const G h8 *vp = (const G h8 *)(vc + (row * n_kv + kh) * 256ul + 32ul * w + 16ul * hl);
            const h8 v0 = vp[0], v1 = vp[1];
#pragma unroll
            for (u32 e = 0; e < 8u; e++) {
              sc[(16u * hl + e) * AL_SS + rl] = v0[e];
              sc[(16u * hl + 8u + e) * AL_SS + rl] = v1[e];
            }
            __asm__ volatile(IE_ASM_WAIT_DS ::: "memory");
            const h8 b0 = *(const LDSP h8 *)(sc + rl * AL_SS + 8u * hl);
            const h8 b1 = *(const LDSP h8 *)(sc + (16u + rl) * AL_SS + 8u * hl);
            v8f t0 = IE_WMMA_F16(ah, b0, a0in);
            t0 = IE_WMMA_F16(al, b0, t0);
            v8f t1 = IE_WMMA_F16(ah, b1, a1in);
            t1 = IE_WMMA_F16(al, b1, t1);
#pragma unroll
            for (u32 v = 0; v < 8u; v++)
              if ((16u * pg + 8u * hl + v) / grp == jj) acc[0][v] = t0[v], acc[1][v] = t1[v];
            __asm__ volatile(IE_ASM_WAIT_DS ::: "memory"); /* the reads before the next pass's writes */
          }
          continue;
        }
#pragma unroll
        for (u32 e = 0; e < 8u; e++) {
          sc[(16u * hl + e) * AL_SS + rl] = vr[kt][0][e];
          sc[(16u * hl + 8u + e) * AL_SS + rl] = vr[kt][1][e];
        }
#elif defined(IE_KV_Q8)
        al_q8_pv_tile(vc, vr[kt], vsc[kt], pp, sc, tr, pos, c0, kt, kend, pg, grp, T, n_kv, kh, w, hl, rl, acc);
        continue;
#else
        LDSP f16 *scl = sc + 32u * AL_SS;
        const float vd = al_lo(vdm[kt]), vm = al_hi(vdm[kt]);
#pragma unroll
        for (u32 e = 0; e < 16u; e++) {
          const float x = __builtin_fmaf((float)((vr[kt][e >> 3] >> (4u * (e & 7u))) & 15u), vd, vm);
          const f16 hv = (f16)x;
          sc[(16u * hl + e) * AL_SS + rl] = hv;
          scl[(16u * hl + e) * AL_SS + rl] = (f16)(x - (float)hv);
        }
#endif
        __asm__ volatile(IE_ASM_WAIT_DS ::: "memory");
        const h8 b0 = *(const LDSP h8 *)(sc + rl * AL_SS + 8u * hl);
        const h8 b1 = *(const LDSP h8 *)(sc + (16u + rl) * AL_SS + 8u * hl);
        const h8 ah = *(const LDSP h8 *)(pp + rl * AL_PS + 16u * kt + 8u * hl);
        const h8 al = *(const LDSP h8 *)(pp + 16u * AL_PS + rl * AL_PS + 16u * kt + 8u * hl);
        acc[0] = IE_WMMA_F16(ah, b0, acc[0]);
        acc[0] = IE_WMMA_F16(al, b0, acc[0]);
        acc[1] = IE_WMMA_F16(ah, b1, acc[1]);
        acc[1] = IE_WMMA_F16(al, b1, acc[1]);
#ifdef IE_KV_Q4
        const h8 c0l = *(const LDSP h8 *)(scl + rl * AL_SS + 8u * hl);
        const h8 c1l = *(const LDSP h8 *)(scl + (16u + rl) * AL_SS + 8u * hl);
        acc[0] = IE_WMMA_F16(ah, c0l, acc[0]);
        acc[1] = IE_WMMA_F16(ah, c1l, acc[1]);
#endif
        __asm__ volatile(IE_ASM_WAIT_DS ::: "memory"); /* the reads before the next tile's writes */
      }
  }
  /* the split's partial results: o rows 8 hl + v (pair 16 pg + 8 hl + v), columns 32 w + 16 dt + rl */
#pragma unroll
  for (u32 v = 0; v < 8u; v++) {
    const u32 pi = 16u * pg + 8u * hl + v;
    if (pi < npair) {
      const u32 j = pi / grp, h = kh * grp + pi % grp;
      if (c0 <= pos + AL_DJ(j)) {
        const u32 ns = al_ns(pos + AL_DJ(j)) - wskip;
        G float *pp = part + j * pst + ((unsigned long)h * (ns + al_ng(ns)) + sg) * AL_PSZ + 4u;
        pp[32u * w + rl] = acc[0][v];
        pp[32u * w + 16u + rl] = acc[1][v];
      }
    }
  }
  if (w == 0u && hl == 0u && cval) {
    const u32 h = kh * grp + ci % grp, ns = al_ns(cpj) - wskip;
    G float *pp = part + cj * pst + ((unsigned long)h * (ns + al_ng(ns)) + sg) * AL_PSZ;
    pp[0] = M;
    pp[1] = L;
  }
  /* make the stores visible, count the split into its group; the last one of a group merges the group. The counters
   * are device-scope relaxed atomics between agent-scope fences (a plain __atomic_ acq_rel is system scope: a cache
   * write-back before it and a cache invalidate after it, for every workgroup) */
  if (AL_DBG & 1) return;
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
  barrier();
  if (w == 0u && hl == 0u) {
    u32 last = 0u;
    if (cval) {
      const u32 ns = al_ns(cpj) - wskip, g = sg / AL_G, in_g = ns - g * AL_G < AL_G ? ns - g * AL_G : AL_G;
      const unsigned long gi = ((unsigned long)cj * n_head + kh * grp + ci % grp) * gmax + g;
      last = __scoped_atomic_fetch_add(&gcount[gi], 1u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE) + 1u == in_g;
    }
    al_last[rl] = last;
  }
  barrier();
  for (u32 x = w; x < 16u; x += 8u) {
    if (!al_last[x]) continue;
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
    const u32 pi = 16u * pg + x, j = pi / grp, h = kh * grp + pi % grp, ns = al_ns(pos + AL_DJ(j)) - wskip, ng = al_ng(ns), g = sg / AL_G;
    const u32 in_g = ns - g * AL_G < AL_G ? ns - g * AL_G : AL_G;
    G float *pb = part + j * pst + (unsigned long)h * (ns + ng) * AL_PSZ; /* this pair's splits, then its groups */
    G float *ox = out ? (G float *)((G u8 *)out + (unsigned long)j * ost) + (unsigned long)h * 256ul : (G float *)0;
    G u8 *oqx = oq ? oq + (unsigned long)j * oqst : oq;
    const G float *gxh = gate ? (const G float *)((const G u8 *)gate + (unsigned long)j * gst) + (unsigned long)h * gstride : gate;
    float M2, L2;
    f32x4 a0, a1;
    al_msum(pb + (unsigned long)g * AL_G * AL_PSZ, in_g, &M2, &L2, &a0, &a1);
    if (l == 0u) gcount[((unsigned long)j * n_head + h) * gmax + g] = 0u;
    if (ng == 1u) {
      al_final(a0, a1, L2, ox, oqx, gxh, h * 8u, n_head * 8u, (LDSP float *)al_lds + w * 256u);
      continue;
    }
    G float *gp = pb + (unsigned long)(ns + g) * AL_PSZ; /* the group's (M, L, o) */
    if (l == 0u) gp[0] = M2, gp[1] = L2;
    *(G f32x4 *)(gp + 4u + 4u * l) = a0;
    *(G f32x4 *)(gp + 132u + 4u * l) = a1;
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
    u32 done = 0u;
    if (l == 0u) done = __scoped_atomic_fetch_add(&count[j * n_head + h], 1u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE) + 1u == ng;
    if (!__builtin_amdgcn_readfirstlane(done)) continue;
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
    al_msum(pb + (unsigned long)ns * AL_PSZ, ng, &M2, &L2, &a0, &a1);
    if (l == 0u) count[j * n_head + h] = 0u;
    al_final(a0, a1, L2, ox, oqx, gxh, h * 8u, n_head * 8u, (LDSP float *)al_lds + w * 256u);
  }
}
#ifdef AL_EARLYV
#define AL_E0 1
#else
#define AL_E0 0
#endif
KERNEL ie_attn_long(const G float *q, const G kvt *kc, const G kvt *vc, G float *part, G float *out, u32 pos, u32 n_head,
                    u32 n_kv, u32 T, u32 npg, G u32 *count, G u32 *gcount, u32 gmax, G u8 *oq, const G float *gate,
                    u32 gstride, u32 qst, u32 ost, u32 oqst, u32 gst, u32 pstride, const G u8 *tr) {
  al_body(q, kc, vc, part, out, pos, n_head, n_kv, T, npg, count, gcount, gmax, oq, gate, gstride, qst, ost, oqst, gst, pstride, AL_E0, tr);
}
/* The same with the V loads first (launches of fewer than 64 workgroups, ie_attn_long_e, IE_ATTN_LONG_E=0: off). */
KERNEL ie_attn_long_e(const G float *q, const G kvt *kc, const G kvt *vc, G float *part, G float *out, u32 pos, u32 n_head,
                      u32 n_kv, u32 T, u32 npg, G u32 *count, G u32 *gcount, u32 gmax, G u8 *oq, const G float *gate,
                      u32 gstride, u32 qst, u32 ost, u32 oqst, u32 gst, u32 pstride, const G u8 *tr) {
  al_body(q, kc, vc, part, out, pos, n_head, n_kv, T, npg, count, gcount, gmax, oq, gate, gstride, qst, ost, oqst, gst, pstride, 1, tr);
}

/* decode-expert: T=1 hd=256 grp=8 FP16 KV Flash-Decoding (ie_attn_dec_f16 v3) */
#if !defined(IE_KV_QUANT)
#ifndef AD_NT
#define AD_NT 1
#endif
#if AD_NT
#define AD_LD(p) __builtin_nontemporal_load((const G h8 *)(p))
#else
#define AD_LD(p) (*(const G h8 *)(p))
#endif
#ifndef AD_U
#define AD_U 2u
#endif

static LDS float ad_q[8][256] __attribute__((aligned(16)));
static LDS float ad_m[8];
static LDS float ad_l[8];
static LDS u32 ad_last_wg;

static inline __attribute__((always_inline)) float ad_wsum(float v) {
  v += shfl_xor_f(v, 16u);
  v += shfl_xor_f(v, 8u);
  v += shfl_xor_f(v, 4u);
  v += shfl_xor_f(v, 2u);
  v += shfl_xor_f(v, 1u);
  return v;
}

static inline __attribute__((always_inline)) void ad_step_h8(
    u32 l, h8 kv, h8 vv, float m[8], float ls[8], f32x4 o0[8], f32x4 o1[8]) {
  const f32x4 k0 = {(float)kv[0], (float)kv[1], (float)kv[2], (float)kv[3]};
  const f32x4 k1 = {(float)kv[4], (float)kv[5], (float)kv[6], (float)kv[7]};
  const f32x4 v0 = {(float)vv[0], (float)vv[1], (float)vv[2], (float)vv[3]};
  const f32x4 v1 = {(float)vv[4], (float)vv[5], (float)vv[6], (float)vv[7]};
#pragma unroll
  for (u32 h = 0; h < 8u; h++) {
    const f32x4 q0 = *(const LDSP f32x4 *)(ad_q[h] + 8u * l);
    const f32x4 q1 = *(const LDSP f32x4 *)(ad_q[h] + 8u * l + 4u);
    const f32x4 d = q0 * k0 + q1 * k1;
    const float s = ad_wsum((d[0] + d[1]) + (d[2] + d[3]));
    const float mn = __builtin_fmaxf(m[h], s);
    const float a = ls[h] > 0.0f ? __builtin_expf(m[h] - mn) : 0.0f;
    const float b = __builtin_expf(s - mn);
    m[h] = mn;
    ls[h] = __builtin_fmaf(ls[h], a, b);
    o0[h] = o0[h] * a + v0 * b;
    o1[h] = o1[h] * a + v1 * b;
  }
}

KERNEL ie_attn_dec_f16(const G float *q, const G kvt *kc, const G kvt *vc, G float *part, G float *out,
                       u32 pos, u32 n_head, u32 n_kv, u32 ns_dec, G u32 *count, G u8 *oq,
                       const G float *gate, u32 gstride) {
  const u32 kh = __builtin_amdgcn_readfirstlane(wgid() % n_kv);
  const u32 sg = __builtin_amdgcn_readfirstlane(wgid() / n_kv);
  const u32 w = __builtin_amdgcn_readfirstlane(tid() >> 5);
  const u32 l = lane();
  const u32 kend = pos + 1u;

#pragma unroll
  for (u32 h = 0; h < 8u; h++) {
    ad_q[h][tid()] = q[(unsigned long)(kh * 8u + h) * 256ul + tid()] * 0.0625f;
  }
  lbarrier();

  const u32 per_wg = (kend + ns_dec - 1u) / ns_dec;
  const u32 k0 = sg * per_wg;
  const u32 k1 = k0 + per_wg < kend ? k0 + per_wg : kend;
  const u32 nkeys = k1 > k0 ? k1 - k0 : 0u;
  const u32 per_w = (nkeys + 7u) >> 3;
  const u32 r0 = k0 + w * per_w;
  const u32 r1 = r0 + per_w < k1 ? r0 + per_w : k1;

  f32x4 o0[8], o1[8];
  float m[8], ls[8];
#pragma unroll
  for (u32 h = 0; h < 8u; h++) {
    o0[h] = (f32x4){0.0f, 0.0f, 0.0f, 0.0f};
    o1[h] = (f32x4){0.0f, 0.0f, 0.0f, 0.0f};
    m[h] = -__builtin_inff();
    ls[h] = 0.0f;
  }

  const unsigned long row_stride = (unsigned long)n_kv * 256ul;
  const unsigned long head_off = (unsigned long)kh * 256ul + 8ul * l;

  u32 r = r0;
  for (; r + AD_U <= r1; r += AD_U) {
    h8 kr[AD_U], vr[AD_U];
#pragma unroll
    for (u32 u = 0; u < AD_U; u++) {
      const unsigned long off = (unsigned long)(r + u) * row_stride + head_off;
      kr[u] = AD_LD(kc + off);
      vr[u] = AD_LD(vc + off);
    }
#pragma unroll
    for (u32 u = 0; u < AD_U; u++) {
      ad_step_h8(l, kr[u], vr[u], m, ls, o0, o1);
    }
  }
  for (; r < r1; r++) {
    const unsigned long off = (unsigned long)r * row_stride + head_off;
    const h8 kr = AD_LD(kc + off);
    const h8 vr = AD_LD(vc + off);
    ad_step_h8(l, kr, vr, m, ls, o0, o1);
  }

  lbarrier();
#pragma unroll
  for (u32 h = 0; h < 8u; h++) {
    if (l == 0u) ad_m[w] = m[h], ad_l[w] = ls[h];
    *(LDSP f32x4 *)(ad_q[w] + 8u * l) = o0[h];
    *(LDSP f32x4 *)(ad_q[w] + 8u * l + 4u) = o1[h];
    lbarrier();
    float M = ad_m[0];
#pragma unroll
    for (u32 x = 1; x < 8u; x++) M = __builtin_fmaxf(M, ad_m[x]);
    float L = 0.0f, od = 0.0f;
#pragma unroll
    for (u32 x = 0; x < 8u; x++) {
      const float wt = ad_l[x] > 0.0f ? __builtin_expf(ad_m[x] - M) : 0.0f;
      L += ad_l[x] * wt;
      od = __builtin_fmaf(ad_q[x][tid()], wt, od);
    }
    const u32 gh = kh * 8u + h;
    G float *pp = part + ((unsigned long)gh * ns_dec + sg) * AL_PSZ;
    pp[4u + tid()] = od;
    if (tid() == 0u) pp[0] = M, pp[1] = L;
    lbarrier();
  }

  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
  barrier();
  if (tid() == 0u) {
    ad_last_wg = __scoped_atomic_fetch_add(&count[kh], 1u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE) + 1u == ns_dec;
  }
  barrier();
  if (!ad_last_wg) return;
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
  if (tid() == 0u) count[kh] = 0u;

  const u32 gh = kh * 8u + w;
  G float *pb = part + (unsigned long)gh * ns_dec * AL_PSZ;
  G float *ox = out ? out + (unsigned long)gh * 256ul : (G float *)0;
  const G float *gxh = gate ? gate + (unsigned long)gh * gstride : gate;
  float M2, L2;
  f32x4 a0, a1;
  al_msum(pb, ns_dec, &M2, &L2, &a0, &a1);
  al_final(a0, a1, L2, ox, oq, gxh, gh * 8u, n_head * 8u, ad_q[w]);
}
#endif
/* Single-KV-pass T=2..16 hd=256 grp=8 FP16 Flash-Decoding v2 for spec-decode verify (chain & DDTree).
 * Native gfx1151 FP16 WMMA, nparts=1: 8 waves = 8 query tiles (128 pairs = ALL T<=16 tokens x 8 heads in ONE KV pass!).
 * 0 cross-wave score LDS, 2 lbarriers/tile, 8x packed b32 V-transpose into 16B-aligned av_vt[32][136] (0-overlap b128 reads),
 * 1-cycle DPP + ds_swizzle softmax reductions (0 ds_bpermute), 24,324 B LDS (2 WGs/CU), 0 spills. */
#if defined(__GFX11__) && !defined(IE_KV_QUANT)
typedef _Float16 av_h2 __attribute__((ext_vector_type(2)));
static LDS union {
  f16 k[16][264];             /* 8,448 B (16 keys x 256 dims, 16B aligned stride 264) */
  float ob[8][256];           /* 8,192 B (al_final wave scratch after KV loop) */
} av_ko __attribute__((aligned(16)));
/* 32 dim-groups x (8 dims * 16 keys + 8 pad f16) = 8,704 B: 16B-aligned rows, 4-way b32 write, 0-overlap b128 read */
static LDS f16 av_vt[32][136] __attribute__((aligned(16)));
static LDS f16 av_p[8][16][24] __attribute__((aligned(16))); /* 6,144 B */
static LDS u32 av_last_wg;                                   /*     4 B -> total 23,300 B (22.75 KB -> 2 WGs/CU) */

static inline __attribute__((always_inline)) iwc_h16 av11_ld(const LDSP f16 *p) {
  const h8 a = *(const LDSP h8 *)p, b = *(const LDSP h8 *)(p + 8);
  return __builtin_shufflevector(a, b, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
}

static inline __attribute__((always_inline)) float av_exp2f(float x) {
#if defined(__AMDGCN__)
  float r;
  __asm__("v_exp_f32 %0, %1" : "=v"(r) : "v"(x));
  return r;
#else
  return __builtin_exp2f(x);
#endif
}

static inline __attribute__((always_inline)) float av_h16_max(float x) {
  x = __builtin_fmaxf(x, I2F(__builtin_amdgcn_update_dpp(F2I(x), F2I(x), 0xB1, 0xF, 0xF, false)));
  x = __builtin_fmaxf(x, I2F(__builtin_amdgcn_update_dpp(F2I(x), F2I(x), 0x4E, 0xF, 0xF, false)));
  x = __builtin_fmaxf(x, I2F(__builtin_amdgcn_ds_swizzle(F2I(x), 0x101F)));
  x = __builtin_fmaxf(x, I2F(__builtin_amdgcn_ds_swizzle(F2I(x), 0x201F)));
  return x;
}

static inline __attribute__((always_inline)) float av_h16_sum(float x) {
  x += I2F(__builtin_amdgcn_update_dpp(F2I(x), F2I(x), 0xB1, 0xF, 0xF, false));
  x += I2F(__builtin_amdgcn_update_dpp(F2I(x), F2I(x), 0x4E, 0xF, 0xF, false));
  x += I2F(__builtin_amdgcn_ds_swizzle(F2I(x), 0x101F));
  x += I2F(__builtin_amdgcn_ds_swizzle(F2I(x), 0x201F));
  return x;
}

static inline __attribute__((always_inline)) void av_msum(
    const G float *pb, u32 ns, float *Mo, float *Lo, f32x4 *a0, f32x4 *a1) {
  const u32 l = lane();
  float M = -__builtin_inff();
  for (u32 k = 0; k < ns; k++) {
    const G float *p = pb + (unsigned long)k * AL_PSZ;
    if (p[1] > 0.0f) M = __builtin_fmaxf(M, p[0]);
  }
  float L = 0.0f;
  f32x4 s0 = (f32x4){0.0f, 0.0f, 0.0f, 0.0f}, s1 = s0;
  for (u32 k = 0; k < ns; k++) {
    const G float *p = pb + (unsigned long)k * AL_PSZ;
    const float lk = p[1];
    const float wt = lk > 0.0f ? av_exp2f(p[0] - M) : 0.0f;
    L += lk * wt;
    s0 += *(const G f32x4 *)(p + 4u + 4u * l) * wt;
    s1 += *(const G f32x4 *)(p + 132u + 4u * l) * wt;
  }
  *Mo = M, *Lo = L, *a0 = s0, *a1 = s1;
}

KERNEL ie_attn_ver_f16(const G float *q, const G kvt *kc, const G kvt *vc, G float *part, G float *out,
                       u32 pos, u32 n_head, u32 n_kv, u32 T, u32 ns_ver, u32 npg_v,
                       G u32 *count, G u8 *oq, const G float *gate, u32 gstride,
                       u32 qst, u32 ost, u32 oqst, u32 gst, u32 pstride, const G u8 *tr) {
  (void)npg_v;
  const u32 kh = __builtin_amdgcn_readfirstlane(wgid() % n_kv);
  const u32 sg = __builtin_amdgcn_readfirstlane(wgid() / n_kv);
  const u32 t_id = tid();
  const u32 w = __builtin_amdgcn_readfirstlane(t_id >> 5);
  const u32 npair = __builtin_amdgcn_readfirstlane(8u * T);
  const int on = 16u * w < npair;
  const u32 kend = __builtin_amdgcn_readfirstlane(pos + (tr ? (u32)tr[368] : T));
  const u32 ntiles = (kend + 15u) >> 4;
  const u32 t_per_wg = (ntiles + ns_ver - 1u) / ns_ver;
  const u32 k0 = sg * t_per_wg * 16u;
  const u32 k1_raw = k0 + t_per_wg * 16u;
  const u32 k1 = k1_raw < kend ? k1_raw : kend;

  /* Wave-uniform token indices and tree ancestor bitmasks for this wave's query tile (2 tokens x 8 heads = 16 pairs) */
  const u32 j0 = 2u * w;
  const u32 j1 = j0 + 1u;
  const u32 anc0 = (tr && j0 < T) ? ((u32)tr[336u + 2u * j0] | ((u32)tr[337u + 2u * j0] << 8) | 1u) : 0u;
  const u32 anc1 = (tr && j1 < T) ? ((u32)tr[336u + 2u * j1] | ((u32)tr[337u + 2u * j1] << 8) | 1u) : 0u;

  /* Load scaled Q across ALL 256 dims into h8 qa[16] (64 VGPRs/wave) */
  const float scale = 0.09016844005556021f; /* log2(e) / sqrt(256) */
  h8 qa[16];
  if (on) {
    const u32 l0 = t_id & 31u, hl0 = l0 >> 4, rl0 = l0 & 15u;
    const u32 pi = 16u * w + rl0;
    if (pi < npair) {
      const u32 jq = pi >> 3, hq = kh * 8u + (pi & 7u);
      const G f32x4 *qr4 = (const G f32x4 *)((const G float *)((const G u8 *)q + (unsigned long)jq * qst) + (unsigned long)hq * 256ul);
#pragma unroll
      for (u32 ks = 0; ks < 16u; ks++) {
        const f32x4 x0 = qr4[ks * 4u + hl0 * 2u] * scale;
        const f32x4 x1 = qr4[ks * 4u + hl0 * 2u + 1u] * scale;
        qa[ks] = (h8){(f16)x0[0], (f16)x0[1], (f16)x0[2], (f16)x0[3], (f16)x1[0], (f16)x1[1], (f16)x1[2], (f16)x1[3]};
      }
    } else {
#pragma unroll
      for (u32 ks = 0; ks < 16u; ks++) qa[ks] = (h8)(0.0f);
    }
  }

  v8f o[16];
  const v8f zero = (v8f)(0.0f);
  float mv[8], lsv[8];
#pragma unroll
  for (u32 nt = 0; nt < 16u; nt++) o[nt] = zero;
#pragma unroll
  for (u32 v = 0; v < 8u; v++) mv[v] = -__builtin_inff(), lsv[v] = 0.0f;

  const unsigned long kvd = (unsigned long)n_kv * 256ul;
  const unsigned long kh_off = (unsigned long)kh * 256ul;

  for (u32 kb = k0; kb < k1; kb += 16u) {
    u32 ti = t_id;
    __asm__ volatile("" : "+v"(ti));
    const u32 lr0 = ti >> 5, lc8 = ti & 31u; /* wave lr0 loads 2 CONSECUTIVE keys 2*lr0, 2*lr0+1 */
    const int full_unmasked = (kb + 15u < pos) && (kb + 15u < kend);
    const u32 p0 = kb + 2u * lr0, p1 = p0 + 1u;
    const unsigned long off0 = (unsigned long)p0 * kvd;
    const G kvt *kc0 = kc + kh_off + 8u * lc8 + off0;
    const G kvt *vc0 = vc + kh_off + 8u * lc8 + off0;
    u32x4 k0v, k1v, v0u, v1u;
    if (full_unmasked) {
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
    *(LDSP u32x4 *)(av_ko.k[2u * lr0] + 8u * lc8) = k0v;
    *(LDSP u32x4 *)(av_ko.k[2u * lr0 + 1u] + 8u * lc8) = k1v;
    {
      const h8 v0h = __builtin_bit_cast(h8, v0u);
      const h8 v1h = __builtin_bit_cast(h8, v1u);
      LDSP f16 *vgrp = av_vt[lc8] + 2u * lr0;
#pragma unroll
      for (u32 e = 0; e < 8u; e++) {
        *(LDSP av_h2 *)(vgrp + 16u * e) = (av_h2){v0h[e], v1h[e]};
      }
    }
    lbarrier();

    if (on) {
      u32 ti2 = t_id;
      __asm__ volatile("" : "+v"(ti2));
      const u32 w_k = ti2 >> 5, hl_k = (ti2 & 31u) >> 4, rl_k = ti2 & 15u;
      /* Q @ K^T: 16 native gfx11 FP16 WMMAs over ALL 256 dims (0 cross-wave LDS sync!) */
      v8f s = zero;
#pragma unroll
      for (u32 ks = 0; ks < 16u; ks++) {
        iwc_u4 q4 = __builtin_bit_cast(iwc_u4, qa[ks]);
        __asm__ volatile("" : "+v"(q4));
        const iwc_h16 qk = __builtin_bit_cast(iwc_h16, iwc_ab4(q4));
        s = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(qk, av11_ld(av_ko.k[rl_k] + 16u * ks), s);
        __asm__ volatile("" : "+v"(s));
      }

      if (!full_unmasked) {
        const u32 key = kb + rl_k;
        const int vis0 = (j0 < T) && (key < kend) &&
                         (tr ? (key < pos || (((anc0 >> (key - pos)) & 1u) != 0u)) : (key <= pos + j0));
        const int vis1 = (j1 < T) && (key < kend) &&
                         (tr ? (key < pos || (((anc1 >> (key - pos)) & 1u) != 0u)) : (key <= pos + j1));
#pragma unroll
        for (u32 v = 0; v < 8u; v++) {
          if (!(v < 4u ? vis0 : vis1)) s[v] = -__builtin_inff();
        }
      }

      /* Fast online softmax: VGPR mv[8]/lsv[8] (0 m/ls LDS ops & 0 av_h16_sum in loop!),
       * wave-uniform ballot(mn != m_old) skips cf exp2f & all 16 o[nt][v] *= cf on ~85-92% of rows! */
#pragma unroll
      for (u32 v = 0; v < 8u; v++) {
        const u32 row = 2u * v + hl_k;
        const float sv = s[v];
        const float rm = av_h16_max(sv);
        const float m_old = mv[v];
        const float mn = __builtin_fmaxf(m_old, rm);
        const int valid = mn != -__builtin_inff();
        const float mz = valid ? mn : 0.0f;
        if (__builtin_amdgcn_ballot_w32(mn != m_old)) {
          const float cf = (valid && m_old != -__builtin_inff()) ? av_exp2f(m_old - mz) : 0.0f;
          lsv[v] *= cf;
          mv[v] = mn;
#pragma unroll
          for (u32 nt = 0; nt < 16u; nt++) {
            o[nt][v] *= cf;
            __asm__ volatile("" : "+v"(o[nt]));
          }
        }
        const float pv = (valid && sv != -__builtin_inff()) ? av_exp2f(sv - mz) : 0.0f;
        lsv[v] += pv;
        av_p[w_k][row][rl_k] = (f16)pv;
        __asm__ volatile("" : "+v"(s));
      }
      __asm__ volatile(IE_ASM_WAIT_DS ::: "memory");

      /* P @ V: 16 native gfx11 FP16 WMMAs over ALL 256 output dims (16B-aligned 0-overlap b128 loads) */
      const iwc_h16 pa = av11_ld(av_p[w_k][rl_k]);
      const u32 vg_off = rl_k >> 3, vs_off = (rl_k & 7u) * 16u;
#pragma unroll
      for (u32 nt = 0; nt < 16u; nt++) {
        o[nt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(pa, av11_ld(av_vt[2u * nt + vg_off] + vs_off), o[nt]);
        __asm__ volatile("" : "+v"(o[nt]));
      }
    }
    lbarrier();
  }

  /* Reduce per-lane lsv[v] ONCE after KV loop and store split partials into part (active waves only) */
  const unsigned long pst = pstride;
  if (on) {
    const u32 l = t_id & 31u, hl = l >> 4, rl = l & 15u;
#pragma unroll
    for (u32 v = 0; v < 8u; v++) {
      const float ls_tot = av_h16_sum(lsv[v]);
      const u32 r = 2u * v + hl;
      const u32 pi = 16u * w + r;
      if (pi < npair) {
        const u32 j = pi >> 3, h = kh * 8u + (pi & 7u);
        G float *pp = part + (unsigned long)j * pst + ((unsigned long)h * ns_ver + sg) * AL_PSZ;
        if (rl == 0u) pp[0] = mv[v], pp[1] = ls_tot;
#pragma unroll
        for (u32 nt = 0; nt < 16u; nt++) pp[4u + 16u * nt + rl] = o[nt][v];
      }
    }
  }

  /* Atomic barrier across splits for kh; last split reduces all npair pairs across all 8 waves */
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
  barrier();
  if (t_id == 0u) {
    av_last_wg = __scoped_atomic_fetch_add(&count[kh], 1u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE) + 1u == ns_ver;
  }
  barrier();
  if (!av_last_wg) return;
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
  if (t_id == 0u) count[kh] = 0u;

  for (u32 pi = w; pi < npair; pi += 8u) {
    const u32 j = pi >> 3, h = kh * 8u + (pi & 7u);
    const G float *pb = part + (unsigned long)j * pst + (unsigned long)h * ns_ver * AL_PSZ;
    G float *ox = out ? (G float *)((G u8 *)out + (unsigned long)j * ost) + (unsigned long)h * 256ul : (G float *)0;
    G u8 *oqx = oq ? oq + (unsigned long)j * oqst : oq;
    const G float *gxh = gate ? (const G float *)((const G u8 *)gate + (unsigned long)j * gst) + (unsigned long)h * gstride : gate;
    float M2, L2;
    f32x4 a0, a1;
    av_msum(pb, ns_ver, &M2, &L2, &a0, &a1);
    al_final(a0, a1, L2, ox, oqx, gxh, h * 8u, n_head * 8u, av_ko.ob[w]);
  }
}
#endif


#include "ie_attn_long128.inc" /* the same for heads of 128 (Qwen3) */
#include "ie_attn_long_mp_q8.inc" /* single-KV-pass multi-pair-group Q8 long attention (npg = 2 .. 3) */
#endif

/* === 1M-Context On-the-Fly RoPE Filler (ie_rope_fill) ===
 * Exact 111-bit 3-part FP64 Cody-Waite reduction modulo pi/2 + degree-10/11 FP32 Horner.
 * 0-ULP exact vs host (float)cos((double)p * inv_freq[j]) / sin up to p > 20,000,000, 0 libm.
 * ISA (gfx1151): 11 VGPRs, 22 SGPRs, 0 spills, 0 scratch, 0 LDS, w=16. */
#define IE_RF_INV_PIO2 0x1.45f306dc9c883p-1 /* 2 / pi */
#define IE_RF_PIO2_1   0x1.921fb54000000p+0 /* high 29 bits of pi/2 */
#define IE_RF_PIO2_2   0x1.10b4611000000p-30 /* mid 29 bits of pi/2 */
#define IE_RF_PIO2_3   0x1.4c4c6628b80dcp-59 /* low 53 bits of pi/2 */

KERNEL ie_rope_fill(const G double *inv_freq, G float *rcos, G float *rsin, u32 pos0, u32 T, u32 half) {
  if (!inv_freq || !rcos || !rsin || T == 0u || half == 0u) return;
  const unsigned long total = (unsigned long)T * (unsigned long)half;
  const unsigned long idx = (unsigned long)wgid() * 256ul + (unsigned long)tid();
  if (idx >= total) return;
  u32 dt, j;
  if (half == 32u) {
    dt = (u32)(idx >> 5u);
    j = (u32)(idx & 31u);
  } else if (half == 64u) {
    dt = (u32)(idx >> 6u);
    j = (u32)(idx & 63u);
  } else {
    dt = (u32)(idx / (unsigned long)half);
    j = (u32)(idx - (unsigned long)dt * (unsigned long)half);
  }
  const double p = (double)((unsigned long)pos0 + (unsigned long)dt);
  const double th = p * inv_freq[j];
  const double kd = __builtin_rint(th * IE_RF_INV_PIO2);
  const long long ki = (long long)kd;
  double r = __builtin_fma(-kd, IE_RF_PIO2_1, th);
  r = __builtin_fma(-kd, IE_RF_PIO2_2, r);
  r = __builtin_fma(-kd, IE_RF_PIO2_3, r);
  const float rf = (float)r;
  const float r2 = rf * rf;
  float c = __builtin_fmaf(r2, -1.0f / 3628800.0f, 1.0f / 40320.0f);
  c = __builtin_fmaf(r2, c, -1.0f / 720.0f);
  c = __builtin_fmaf(r2, c, 1.0f / 24.0f);
  c = __builtin_fmaf(r2, c, -0.5f);
  c = __builtin_fmaf(r2, c, 1.0f);
  float s = __builtin_fmaf(r2, -1.0f / 39916800.0f, 1.0f / 362880.0f);
  s = __builtin_fmaf(r2, s, -1.0f / 5040.0f);
  s = __builtin_fmaf(r2, s, 1.0f / 120.0f);
  s = __builtin_fmaf(r2, s, -1.0f / 6.0f);
  s = __builtin_fmaf(r2 * rf, s, rf);
  const u32 q = (u32)ki & 3u;
  const float co = (q & 1u) ? -s : c;
  const float so = (q & 1u) ?  c : s;
  rcos[idx] = (q & 2u) ? -co : co;
  rsin[idx] = (q & 2u) ? -so : so;
}

/* === Split-KV Prefill FlashAttention for Cached Long-Context Turns (ie_attn_fa_splitk) ===
 * Single-pass FP16 WMMA hd=256 grp=8, BK=32 split-phase (2 lbarriers per 32 keys, 4x overlapped
 * temporal K/V global_load_b128, 8x packed ds_store_b64 V-transpose, ballot_w32 rescale skip,
 * exact av_msum + al_final with sigmoid gate, fused Q8_0 quant, and dead-B elision).
 * Tile-innermost grid (tile, kh, sg) keeps all ntile query tiles on the SAME KV slice in L2/MALL!
 * ISA (gfx1151): 237 VGPRs, 53 SGPRs, 0 spills, 0 scratch, 40,964 B LDS, w=6. */
#if defined(__GFX11__) && !defined(IE_KV_QUANT)
typedef _Float16 fsk_h4 __attribute__((ext_vector_type(4)));
static LDS union {
  f16 k[32][264];            /* 16,896 B (32 keys x 256 dims, 16B aligned stride 264) */
  float ob[8][256];          /*  8,192 B (al_final wave scratch after KV loop) */
} fsk_ko __attribute__((aligned(16)));
static LDS f16 fsk_vt[32][264] __attribute__((aligned(16)));  /* 16,896 B (32 dim-groups x 8 dims x 32 keys + 8 pad) */
static LDS f16 fsk_p[8][16][24] __attribute__((aligned(16))); /*  6,144 B (reused across both 16-key halves) */
static LDS float fsk_m[8][16];                                /*    512 B */
static LDS float fsk_ls[8][16];                               /*    512 B */
static LDS u32 fsk_last_wg;                                   /*      4 B -> total 40,964 B */

KERNEL ie_attn_fa_splitk(const G float *q, const G kvt *kc, const G kvt *vc, G float *part, G float *out,
                         u32 pos0, u32 n_head, u32 n_kv, u32 T, u32 nsplit, G u32 *count, G u8 *qo,
                         const G float *gate, u32 gstride, u32 qs, u32 os, u32 oqs, u32 gs) {
  const u32 ntile = __builtin_amdgcn_readfirstlane((T + 15u) >> 4);
  const u32 tile = __builtin_amdgcn_readfirstlane(wgid() % ntile);
  const u32 kh = __builtin_amdgcn_readfirstlane((wgid() / ntile) % n_kv);
  const u32 sg = __builtin_amdgcn_readfirstlane(wgid() / (ntile * n_kv));
  const u32 t_id = tid();
  const u32 w = __builtin_amdgcn_readfirstlane(t_id >> 5);
  const u32 h = __builtin_amdgcn_readfirstlane(kh * 8u + w);
  const u32 t0 = __builtin_amdgcn_readfirstlane(16u * tile);
  const u32 tlast = __builtin_amdgcn_readfirstlane(t0 + 15u < T ? t0 + 15u : T - 1u);
  const u32 kend_all = __builtin_amdgcn_readfirstlane(pos0 + T);
  const u32 kend_tile = __builtin_amdgcn_readfirstlane(pos0 + tlast + 1u);
  const u32 ntiles_kv = __builtin_amdgcn_readfirstlane((kend_all + 31u) >> 5);
  const u32 t_per_wg = __builtin_amdgcn_readfirstlane((ntiles_kv + nsplit - 1u) / nsplit);
  const u32 k0 = __builtin_amdgcn_readfirstlane(sg * t_per_wg * 32u);
  const u32 k1_raw = __builtin_amdgcn_readfirstlane(k0 + t_per_wg * 32u);
  const u32 k1 = __builtin_amdgcn_readfirstlane(k1_raw < kend_tile ? k1_raw : kend_tile);

  const float scale = 0.09016844005556021f; /* log2(e) / sqrt(256) */
  h8 qa[16];
  {
    const u32 l0 = t_id & 31u, hl0 = l0 >> 4, rl0 = l0 & 15u;
    const u32 tq = t0 + rl0 < T ? t0 + rl0 : T - 1u;
    const G f32x4 *qr4 = (const G f32x4 *)((const G float *)((const G u8 *)q + (unsigned long)tq * qs) + (unsigned long)h * 256ul);
#pragma unroll
    for (u32 ks = 0; ks < 16u; ks++) {
      const f32x4 x0 = qr4[ks * 4u + hl0 * 2u] * scale;
      const f32x4 x1 = qr4[ks * 4u + hl0 * 2u + 1u] * scale;
      qa[ks] = (h8){(f16)x0[0], (f16)x0[1], (f16)x0[2], (f16)x0[3], (f16)x1[0], (f16)x1[1], (f16)x1[2], (f16)x1[3]};
      __asm__ volatile("" : "+v"(qa[ks]));
    }
  }
  if ((t_id & 15u) == 0u) {
    const u32 hl0 = (t_id & 31u) >> 4;
#pragma unroll
    for (u32 v = 0; v < 8u; v++) {
      fsk_m[w][2u * v + hl0] = -__builtin_inff();
      fsk_ls[w][2u * v + hl0] = 0.0f;
    }
  }
  lbarrier();

  v8f o[16];
  const v8f zero = (v8f)(0.0f);
#pragma unroll
  for (u32 nt = 0; nt < 16u; nt++) o[nt] = zero;

  const unsigned long kvd = (unsigned long)n_kv * 256ul;
  const unsigned long kh_off = (unsigned long)kh * 256ul;

  for (u32 kb = k0; kb < k1; kb += 32u) {
    u32 ti = t_id;
    __asm__ volatile("" : "+v"(ti));
    const u32 lr0 = ti >> 5, lc8 = ti & 31u;
    const int full_unmasked = __builtin_amdgcn_readfirstlane((kb + 31u <= pos0 + t0) && (kb + 31u < kend_tile));
    const u32 p0 = kb + 4u * lr0;
    const unsigned long off0 = (unsigned long)p0 * kvd;
    const G kvt *kc0 = kc + kh_off + 8u * lc8 + off0;
    const G kvt *vc0 = vc + kh_off + 8u * lc8 + off0;
    {
      u32x4 k0v, k1v, k2v, k3v;
      if (full_unmasked) {
        k0v = *(const G u32x4 *)kc0;
        k1v = *(const G u32x4 *)(kc0 + kvd);
        k2v = *(const G u32x4 *)(kc0 + 2ul * kvd);
        k3v = *(const G u32x4 *)(kc0 + 3ul * kvd);
      } else {
        k0v = p0 < kend_tile ? *(const G u32x4 *)kc0 : (u32x4)(0u);
        k1v = p0 + 1u < kend_tile ? *(const G u32x4 *)(kc0 + kvd) : (u32x4)(0u);
        k2v = p0 + 2u < kend_tile ? *(const G u32x4 *)(kc0 + 2ul * kvd) : (u32x4)(0u);
        k3v = p0 + 3u < kend_tile ? *(const G u32x4 *)(kc0 + 3ul * kvd) : (u32x4)(0u);
      }
      *(LDSP u32x4 *)(fsk_ko.k[4u * lr0] + 8u * lc8) = k0v;
      *(LDSP u32x4 *)(fsk_ko.k[4u * lr0 + 1u] + 8u * lc8) = k1v;
      *(LDSP u32x4 *)(fsk_ko.k[4u * lr0 + 2u] + 8u * lc8) = k2v;
      *(LDSP u32x4 *)(fsk_ko.k[4u * lr0 + 3u] + 8u * lc8) = k3v;
    }
    {
      u32x4 v0u, v1u, v2u, v3u;
      if (full_unmasked) {
        v0u = *(const G u32x4 *)vc0;
        v1u = *(const G u32x4 *)(vc0 + kvd);
        v2u = *(const G u32x4 *)(vc0 + 2ul * kvd);
        v3u = *(const G u32x4 *)(vc0 + 3ul * kvd);
      } else {
        v0u = p0 < kend_tile ? *(const G u32x4 *)vc0 : (u32x4)(0u);
        v1u = p0 + 1u < kend_tile ? *(const G u32x4 *)(vc0 + kvd) : (u32x4)(0u);
        v2u = p0 + 2u < kend_tile ? *(const G u32x4 *)(vc0 + 2ul * kvd) : (u32x4)(0u);
        v3u = p0 + 3u < kend_tile ? *(const G u32x4 *)(vc0 + 3ul * kvd) : (u32x4)(0u);
      }
      const h8 v0h = __builtin_bit_cast(h8, v0u);
      const h8 v1h = __builtin_bit_cast(h8, v1u);
      const h8 v2h = __builtin_bit_cast(h8, v2u);
      const h8 v3h = __builtin_bit_cast(h8, v3u);
      LDSP f16 *vgrp = fsk_vt[lc8] + 4u * lr0;
#pragma unroll
      for (u32 e = 0; e < 8u; e++) {
        *(LDSP fsk_h4 *)(vgrp + 32u * e) = (fsk_h4){v0h[e], v1h[e], v2h[e], v3h[e]};
      }
    }
    lbarrier();

    {
      u32 ti2 = t_id;
      __asm__ volatile("" : "+v"(ti2));
      const u32 w_k = ti2 >> 5, hl_k = (ti2 & 31u) >> 4, rl_k = ti2 & 15u;
      const u32 vg_off = rl_k >> 3, vs_off = (rl_k & 7u) * 32u;
#pragma unroll 1
      for (u32 khalf = 0; khalf < 2u; khalf++) {
        const u32 ksub = 16u * khalf;
        if (!full_unmasked && kb + ksub >= kend_tile) break;
        v8f s = zero;
#pragma unroll
        for (u32 ks = 0; ks < 16u; ks++) {
          iwc_u4 q4 = __builtin_bit_cast(iwc_u4, qa[ks]);
          __asm__ volatile("" : "+v"(q4));
          const iwc_h16 qk = __builtin_bit_cast(iwc_h16, iwc_ab4(q4));
          s = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(qk, av11_ld(fsk_ko.k[ksub + rl_k] + 16u * ks), s);
          __asm__ volatile("" : "+v"(s));
        }
        if (!full_unmasked) {
          const u32 key = kb + ksub + rl_k;
          const u32 tp0 = pos0 + t0 + hl_k;
#pragma unroll
          for (u32 v = 0; v < 8u; v++) {
            const u32 tp = tp0 + 2u * v;
            if (key > tp || key >= kend_tile) s[v] = -__builtin_inff();
          }
        }
#pragma unroll
        for (u32 v = 0; v < 8u; v++) {
          const u32 row = 2u * v + hl_k;
          const float sv = s[v];
          const float rm = av_h16_max(sv);
          const float m_old = fsk_m[w_k][row];
          const float mn = __builtin_fmaxf(m_old, rm);
          const int valid = mn != -__builtin_inff();
          const float mz = valid ? mn : 0.0f;
          float cf = 1.0f;
          if (__builtin_amdgcn_ballot_w32(mn != m_old)) {
            cf = (valid && m_old != -__builtin_inff()) ? av_exp2f(m_old - mz) : 0.0f;
            if (rl_k == 0u) fsk_m[w_k][row] = mn;
#pragma unroll
            for (u32 nt = 0; nt < 16u; nt++) {
              o[nt][v] *= cf;
              __asm__ volatile("" : "+v"(o[nt]));
            }
          }
          const float pv = (valid && sv != -__builtin_inff()) ? av_exp2f(sv - mz) : 0.0f;
          const float ps = av_h16_sum(pv);
          if (rl_k == 0u) fsk_ls[w_k][row] = fsk_ls[w_k][row] * cf + ps;
          fsk_p[w_k][row][rl_k] = (f16)pv;
          __asm__ volatile("" : "+v"(s));
        }
        __asm__ volatile(IE_ASM_WAIT_DS ::: "memory");

        const iwc_h16 pa = av11_ld(fsk_p[w_k][rl_k]);
#pragma unroll
        for (u32 nt = 0; nt < 16u; nt++) {
          o[nt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(pa, av11_ld(fsk_vt[2u * nt + vg_off] + vs_off + ksub), o[nt]);
          __asm__ volatile("" : "+v"(o[nt]));
        }
      }
    }
    lbarrier();
  }

  /* Store split partials for valid tokens in tile */
  const unsigned long tile_base = (unsigned long)(kh * ntile + tile) * 128ul;
  {
    const u32 l = t_id & 31u, hl = l >> 4, rl = l & 15u;
#pragma unroll
    for (u32 v = 0; v < 8u; v++) {
      const u32 r = 2u * v + hl;
      if (t0 + r < T) {
        const unsigned long pid = tile_base + (unsigned long)w * 16ul + r;
        G float *pp = part + (pid * (unsigned long)nsplit + sg) * AL_PSZ;
        if (rl == 0u) pp[0] = fsk_m[w][r], pp[1] = fsk_ls[w][r];
#pragma unroll
        for (u32 nt = 0; nt < 16u; nt++) pp[4u + 16u * nt + rl] = o[nt][v];
      }
    }
  }

  /* Atomic barrier across splits for (kh, tile); last split merges and emits gate + fused Q8 */
  const u32 cid = kh * ntile + tile;
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
  barrier();
  if (t_id == 0u) {
    fsk_last_wg = __scoped_atomic_fetch_add(&count[cid], 1u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE) + 1u == nsplit;
  }
  barrier();
  if (!fsk_last_wg) return;
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
  if (t_id == 0u) count[cid] = 0u;

  const u32 nr = __builtin_amdgcn_readfirstlane(T - t0 < 16u ? T - t0 : 16u);
  for (u32 r = 0u; r < nr; r++) {
    const u32 tk = t0 + r;
    const unsigned long pid = tile_base + (unsigned long)w * 16ul + r;
    const G float *pb = part + pid * (unsigned long)nsplit * AL_PSZ;
    G float *ox = out ? (G float *)((G u8 *)out + (unsigned long)tk * os) + (unsigned long)h * 256ul : (G float *)0;
    G u8 *oqx = qo ? qo + (unsigned long)tk * oqs : qo;
    const G float *gxh = gate ? (const G float *)((const G u8 *)gate + (unsigned long)tk * gs) + (unsigned long)h * gstride : gate;
    float M2, L2;
    f32x4 a0, a1;
    av_msum(pb, nsplit, &M2, &L2, &a0, &a1);
    al_final(a0, a1, L2, ox, oqx, gxh, h * 8u, n_head * 8u, fsk_ko.ob[w]);
  }
}
#endif

/* === Qwen4 QSA/DSA Native Sparse Indexer Kernels (r3_ctx1m Patch 2) ===
 * Exact match to llama.cpp qwen4exp.cpp build_qsa_sel:
 *   n_idx_h=4, idx_dim=128, kpool=4, top_k=2048 (512 blocks) + incomplete tail (0..3) [+ DDTree anc].
 * Inline 111-bit FP64 Cody-Waite RoPE (0-ULP vs host cos/sin up to p > 20M, zero dependency on b->rcos). */

#define QSA_INV_PIO2 0x1.45f306dc9c883p-1
#define QSA_PIO2_1   0x1.921fb54000000p+0
#define QSA_PIO2_2   0x1.10b4611000000p-30
#define QSA_PIO2_3   0x1.4c4c6628b80dcp-59
#define QSA_SCORE_SCALE 0.08838834764831845f /* 1 / sqrt(128) */

static inline __attribute__((always_inline)) float qsa_bf16_to_f32(u16 h) {
  return __builtin_bit_cast(float, (u32)h << 16);
}

static inline __attribute__((always_inline)) u16 qsa_f32_to_bf16(float x) {
  u32 u = __builtin_bit_cast(u32, x);
  if ((u & 0x7FFFFFFFu) > 0x7F800000u) return (u16)((u >> 16) | 0x0040u); /* preserve NaN */
  u += 0x7FFFu + ((u >> 16) & 1u); /* round-to-nearest-even */
  return (u16)(u >> 16);
}

static inline __attribute__((always_inline)) void qsa_sincos(u32 pos, double inv_f, float *co_out, float *so_out) {
  const double th = (double)pos * inv_f;
  const double kd = __builtin_rint(th * QSA_INV_PIO2);
  const long long ki = (long long)kd;
  double r = __builtin_fma(-kd, QSA_PIO2_1, th);
  r = __builtin_fma(-kd, QSA_PIO2_2, r);
  r = __builtin_fma(-kd, QSA_PIO2_3, r);
  const float rf = (float)r;
  const float r2 = rf * rf;
  float c = __builtin_fmaf(r2, -1.0f / 3628800.0f, 1.0f / 40320.0f);
  c = __builtin_fmaf(r2, c, -1.0f / 720.0f);
  c = __builtin_fmaf(r2, c, 1.0f / 24.0f);
  c = __builtin_fmaf(r2, c, -0.5f);
  c = __builtin_fmaf(r2, c, 1.0f);
  float s = __builtin_fmaf(r2, -1.0f / 39916800.0f, 1.0f / 362880.0f);
  s = __builtin_fmaf(r2, s, -1.0f / 5040.0f);
  s = __builtin_fmaf(r2, s, 1.0f / 120.0f);
  s = __builtin_fmaf(r2, s, -1.0f / 6.0f);
  s = __builtin_fmaf(r2 * rf, s, rf);
  const u32 q = (u32)ki & 3u;
  const float co = (q & 1u) ? -s : c;
  const float so = (q & 1u) ?  c : s;
  *co_out = (q & 2u) ? -co : co;
  *so_out = (q & 2u) ? -so : so;
}

/* Kernel 1A: Fused BF16 Q+K projection: wqk[640, dim] @ cur[T, dim]^T
 * Grid: (40 row tiles of 16 rows = 640 rows, ceil(T/16) token tiles of <=16 tokens).
 * Rows 0..511 -> q_raw[t, 512] (FP32); rows 512..639 -> k_raw[pos0 + t, 128] (BF16). */
static LDS float qsa_xlds[16][128] __attribute__((aligned(16))); /* 8,192 B */

KERNEL ie_qsa_qk_proj_bf16(const G float *cur, const G u16 *wqk, G float *q_raw, G u16 *k_raw,
                           u32 dim, u32 T, u32 pos0, u32 cur_stride_b) {
  const u32 rg = __builtin_amdgcn_readfirstlane(wgid());
  const u32 tg = __builtin_amdgcn_readfirstlane(tokid());
  const u32 t0 = __builtin_amdgcn_readfirstlane(tg * 16u);
  const u32 nt = __builtin_amdgcn_readfirstlane(T - t0 < 16u ? T - t0 : 16u);
  const u32 t_id = tid();
  const u32 w = __builtin_amdgcn_readfirstlane(t_id >> 5);
  const u32 l = t_id & 31u;
  const u32 r0 = __builtin_amdgcn_readfirstlane(rg * 16u + 2u * w);
  const u32 r1 = r0 + 1u;

  float acc0[16], acc1[16];
#pragma unroll
  for (u32 j = 0; j < 16u; j++) acc0[j] = 0.0f, acc1[j] = 0.0f;

  const G u16 *wr0 = wqk + (unsigned long)r0 * dim;
  const G u16 *wr1 = wqk + (unsigned long)r1 * dim;

  for (u32 k = 0; k < dim; k += 128u) {
    const u32 c4 = t_id & 31u;
    const u32 tk_base = t_id >> 5;
    if (tk_base < nt) {
      const G float *xp = (const G float *)((const G u8 *)cur + (unsigned long)(t0 + tk_base) * cur_stride_b) + k + 4u * c4;
      *(LDSP f32x4 *)(qsa_xlds[tk_base] + 4u * c4) = *(const G f32x4 *)xp;
    }
    if (tk_base + 8u < nt) {
      const G float *xp = (const G float *)((const G u8 *)cur + (unsigned long)(t0 + tk_base + 8u) * cur_stride_b) + k + 4u * c4;
      *(LDSP f32x4 *)(qsa_xlds[tk_base + 8u] + 4u * c4) = *(const G f32x4 *)xp;
    }
    lbarrier();

    const unsigned long long w0q = *(const G unsigned long long *)(wr0 + k + 4u * l);
    const unsigned long long w1q = *(const G unsigned long long *)(wr1 + k + 4u * l);
    const u32 w0a = (u32)w0q, w0b = (u32)(w0q >> 32);
    const u32 w1a = (u32)w1q, w1b = (u32)(w1q >> 32);
    const float a0 = __builtin_bit_cast(float, (w0a & 0xFFFFu) << 16);
    const float a1 = __builtin_bit_cast(float, w0a & 0xFFFF0000u);
    const float a2 = __builtin_bit_cast(float, (w0b & 0xFFFFu) << 16);
    const float a3 = __builtin_bit_cast(float, w0b & 0xFFFF0000u);
    const float b0 = __builtin_bit_cast(float, (w1a & 0xFFFFu) << 16);
    const float b1 = __builtin_bit_cast(float, w1a & 0xFFFF0000u);
    const float b2 = __builtin_bit_cast(float, (w1b & 0xFFFFu) << 16);
    const float b3 = __builtin_bit_cast(float, w1b & 0xFFFF0000u);

    if (nt == 1u) {
      const f32x4 xv = *(const LDSP f32x4 *)(qsa_xlds[0] + 4u * l);
      acc0[0] = __builtin_fmaf(a0, xv[0], __builtin_fmaf(a1, xv[1], __builtin_fmaf(a2, xv[2], __builtin_fmaf(a3, xv[3], acc0[0]))));
      acc1[0] = __builtin_fmaf(b0, xv[0], __builtin_fmaf(b1, xv[1], __builtin_fmaf(b2, xv[2], __builtin_fmaf(b3, xv[3], acc1[0]))));
    } else {
#pragma unroll
      for (u32 j = 0; j < 16u; j++) {
        if (j < nt) {
          const f32x4 xv = *(const LDSP f32x4 *)(qsa_xlds[j] + 4u * l);
          acc0[j] = __builtin_fmaf(a0, xv[0], __builtin_fmaf(a1, xv[1], __builtin_fmaf(a2, xv[2], __builtin_fmaf(a3, xv[3], acc0[j]))));
          acc1[j] = __builtin_fmaf(b0, xv[0], __builtin_fmaf(b1, xv[1], __builtin_fmaf(b2, xv[2], __builtin_fmaf(b3, xv[3], acc1[j]))));
        }
      }
    }
    lbarrier();
  }

#pragma unroll
  for (u32 j = 0; j < 16u; j++) {
    if (j < nt) {
      const float s0 = wave_tree_f(acc0[j]);
      const float s1 = wave_tree_f(acc1[j]);
      if (l == 0u) {
        const u32 tj = t0 + j;
        if (r0 < 512u) {
          q_raw[(unsigned long)tj * 512ul + r0] = s0;
          q_raw[(unsigned long)tj * 512ul + r1] = s1;
        } else {
          const u32 kr = r0 - 512u;
          k_raw[(unsigned long)(pos0 + tj) * 128ul + kr] = qsa_f32_to_bf16(s0);
          k_raw[(unsigned long)(pos0 + tj) * 128ul + kr + 1u] = qsa_f32_to_bf16(s1);
        }
      }
    }
  }
}

/* Kernel 1B: Query RMSNorm + inline 111-bit Cody-Waite RoPE -> q_rot[T, 4, 128] FP16.
 * 1 wave per (t, h) head (8 heads = 2 tokens per WG); lane l holds dims (l, l+32, l+64, l+96).
 * 0 LDS, 0 barriers! Supports DDTree node depth tr[t] when tr != NULL. */
KERNEL ie_qsa_q_norm_rope(const G float *q_raw, const G float *q_norm, const G double *inv_freq,
                          G f16 *q_rot, u32 T, u32 pos0, float eps, const G u8 *tr) {
  const u32 w = __builtin_amdgcn_readfirstlane(tid() >> 5);
  const u32 l = tid() & 31u;
  const u32 hi = __builtin_amdgcn_readfirstlane(wgid() * 8u + w);
  const u32 n_tot = __builtin_amdgcn_readfirstlane(T * 4u);
  if (hi >= n_tot) return;
  const u32 t = hi >> 2;
  const u32 h = hi & 3u;
  const G float *src = q_raw + (unsigned long)hi * 128ul;
  const float x0 = src[l];
  const float x1 = src[l + 32u];
  const float x2 = src[l + 64u];
  const float x3 = src[l + 96u];
  const float ss = wave_tree_f(x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3);
  const float ss0 = I2F(__builtin_amdgcn_readfirstlane(F2I(ss)));
  const float inv = 1.0f / __builtin_sqrtf(ss0 * (1.0f / 128.0f) + eps);
  const float y0 = x0 * inv * q_norm[l];
  const float y1 = x1 * inv * q_norm[l + 32u];
  const float y2 = x2 * inv * q_norm[l + 64u];
  const float y3 = x3 * inv * q_norm[l + 96u];
  const u32 p = tr ? (pos0 + (u32)tr[t]) : (pos0 + t);
  float cs, sn;
  qsa_sincos(p, inv_freq[l], &cs, &sn);
  G f16 *dst = q_rot + ((unsigned long)t * 4ul + h) * 128ul;
  dst[l]       = (f16)(y0 * cs - y1 * sn);
  dst[l + 32u] = (f16)(y0 * sn + y1 * cs);
  dst[l + 64u] = (f16)y2;
  dst[l + 96u] = (f16)y3;
}

/* Kernel 1C: 4-token K mean-pool + RMSNorm + inline 111-bit Cody-Waite RoPE at pos = 4*b -> k_pool[b, 128] FP16.
 * 1 wave per block (8 blocks per WG); lane l holds dims (l, l+32, l+64, l+96). 0 LDS, 0 barriers! */
KERNEL ie_qsa_kpool_norm_rope(const G u16 *k_raw, const G float *k_norm, const G double *inv_freq,
                              G f16 *k_pool, u32 b0, u32 nb, float eps) {
  const u32 w = __builtin_amdgcn_readfirstlane(tid() >> 5);
  const u32 l = tid() & 31u;
  const u32 bi = __builtin_amdgcn_readfirstlane(wgid() * 8u + w);
  if (bi >= nb) return;
  const u32 b = b0 + bi;
  const G u16 *p0 = k_raw + (unsigned long)(4u * b) * 128ul;
  const G u16 *p1 = p0 + 128ul;
  const G u16 *p2 = p0 + 256ul;
  const G u16 *p3 = p0 + 384ul;
  const float x0 = 0.25f * (qsa_bf16_to_f32(p0[l])       + qsa_bf16_to_f32(p1[l])       + qsa_bf16_to_f32(p2[l])       + qsa_bf16_to_f32(p3[l]));
  const float x1 = 0.25f * (qsa_bf16_to_f32(p0[l + 32u]) + qsa_bf16_to_f32(p1[l + 32u]) + qsa_bf16_to_f32(p2[l + 32u]) + qsa_bf16_to_f32(p3[l + 32u]));
  const float x2 = 0.25f * (qsa_bf16_to_f32(p0[l + 64u]) + qsa_bf16_to_f32(p1[l + 64u]) + qsa_bf16_to_f32(p2[l + 64u]) + qsa_bf16_to_f32(p3[l + 64u]));
  const float x3 = 0.25f * (qsa_bf16_to_f32(p0[l + 96u]) + qsa_bf16_to_f32(p1[l + 96u]) + qsa_bf16_to_f32(p2[l + 96u]) + qsa_bf16_to_f32(p3[l + 96u]));
  const float ss = wave_tree_f(x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3);
  const float ss0 = I2F(__builtin_amdgcn_readfirstlane(F2I(ss)));
  const float inv = 1.0f / __builtin_sqrtf(ss0 * (1.0f / 128.0f) + eps);
  const float y0 = x0 * inv * k_norm[l];
  const float y1 = x1 * inv * k_norm[l + 32u];
  const float y2 = x2 * inv * k_norm[l + 64u];
  const float y3 = x3 * inv * k_norm[l + 96u];
  float cs, sn;
  qsa_sincos(4u * b, inv_freq[l], &cs, &sn);
  G f16 *dst = k_pool + (unsigned long)b * 128ul;
  dst[l]       = (f16)(y0 * cs - y1 * sn);
  dst[l + 32u] = (f16)(y0 * sn + y1 * cs);
  dst[l + 64u] = (f16)y2;
  dst[l + 96u] = (f16)y3;
}

#if defined(__GFX11__) && !defined(IE_KV_QUANT)
/* Kernel 2A: T=1 QSA Scoring + Fused 2048-bin Radix-11 Histogram (59v, 10 KB LDS, w=16). */
static LDS float qsa_sq[4][128] __attribute__((aligned(16))); /* 2,048 B */
static LDS u32 qsa_shist[2048];                               /* 8,192 B */

KERNEL ie_qsa_score_t1(const G f16 *q_rot, const G f16 *k_pool, G float *scores, G u32 *hist1,
                       u32 n_pool, u32 nwg) {
  const u32 t_id = tid();
  const u32 w = __builtin_amdgcn_readfirstlane(t_id >> 5);
  const u32 l = t_id & 31u;
  const u32 hl = l >> 4, rl = l & 15u;
  const u32 wg = __builtin_amdgcn_readfirstlane(wgid());

  qsa_sq[t_id >> 7][t_id & 127u] = (float)q_rot[t_id];
  qsa_sq[(t_id + 256u) >> 7][(t_id + 256u) & 127u] = (float)q_rot[t_id + 256u];
#pragma unroll
  for (u32 i = 0; i < 8u; i++) qsa_shist[t_id + 256u * i] = 0u;
  lbarrier();

  const f32x4 q0a = *(const LDSP f32x4 *)(qsa_sq[0] + 8u * rl);
  const f32x4 q0b = *(const LDSP f32x4 *)(qsa_sq[0] + 8u * rl + 4u);
  const f32x4 q1a = *(const LDSP f32x4 *)(qsa_sq[1] + 8u * rl);
  const f32x4 q1b = *(const LDSP f32x4 *)(qsa_sq[1] + 8u * rl + 4u);
  const f32x4 q2a = *(const LDSP f32x4 *)(qsa_sq[2] + 8u * rl);
  const f32x4 q2b = *(const LDSP f32x4 *)(qsa_sq[2] + 8u * rl + 4u);
  const f32x4 q3a = *(const LDSP f32x4 *)(qsa_sq[3] + 8u * rl);
  const f32x4 q3b = *(const LDSP f32x4 *)(qsa_sq[3] + 8u * rl + 4u);

  const u32 per_wg = (n_pool + nwg - 1u) / nwg;
  const u32 b0 = wg * per_wg;
  const u32 b1 = b0 + per_wg < n_pool ? b0 + per_wg : n_pool;

  /* Wave-uniform loop over bb = b0 + 2*w so hl=0 and hl=1 ALWAYS execute av_h16_sum in lockstep! */
  u32 bb = b0 + 2u * w;
  for (; bb + 17u < b1; bb += 32u) {
    const u32 b = bb + hl;
    const h8 kv0 = __builtin_nontemporal_load((const G h8 *)(k_pool + (unsigned long)b * 128ul + 8ul * rl));
    const h8 kv1 = __builtin_nontemporal_load((const G h8 *)(k_pool + (unsigned long)(b + 16u) * 128ul + 8ul * rl));
    {
      const f32x4 k0 = {(float)kv0[0], (float)kv0[1], (float)kv0[2], (float)kv0[3]};
      const f32x4 k1 = {(float)kv0[4], (float)kv0[5], (float)kv0[6], (float)kv0[7]};
      const f32x4 p0 = q0a * k0 + q0b * k1;
      const f32x4 p1 = q1a * k0 + q1b * k1;
      const f32x4 p2 = q2a * k0 + q2b * k1;
      const f32x4 p3 = q3a * k0 + q3b * k1;
      const float s0 = av_h16_sum((p0[0] + p0[1]) + (p0[2] + p0[3]));
      const float s1 = av_h16_sum((p1[0] + p1[1]) + (p1[2] + p1[3]));
      const float s2 = av_h16_sum((p2[0] + p2[1]) + (p2[2] + p2[3]));
      const float s3 = av_h16_sum((p3[0] + p3[1]) + (p3[2] + p3[3]));
      if (rl == 0u) {
        const float sc = QSA_SCORE_SCALE * (__builtin_fmaxf(0.0f, s0) + __builtin_fmaxf(0.0f, s1) +
                                            __builtin_fmaxf(0.0f, s2) + __builtin_fmaxf(0.0f, s3));
        scores[b] = sc;
        __atomic_fetch_add(&qsa_shist[__builtin_bit_cast(u32, sc) >> 20], 1u, __ATOMIC_RELAXED);
      }
    }
    {
      const f32x4 k0 = {(float)kv1[0], (float)kv1[1], (float)kv1[2], (float)kv1[3]};
      const f32x4 k1 = {(float)kv1[4], (float)kv1[5], (float)kv1[6], (float)kv1[7]};
      const f32x4 p0 = q0a * k0 + q0b * k1;
      const f32x4 p1 = q1a * k0 + q1b * k1;
      const f32x4 p2 = q2a * k0 + q2b * k1;
      const f32x4 p3 = q3a * k0 + q3b * k1;
      const float s0 = av_h16_sum((p0[0] + p0[1]) + (p0[2] + p0[3]));
      const float s1 = av_h16_sum((p1[0] + p1[1]) + (p1[2] + p1[3]));
      const float s2 = av_h16_sum((p2[0] + p2[1]) + (p2[2] + p2[3]));
      const float s3 = av_h16_sum((p3[0] + p3[1]) + (p3[2] + p3[3]));
      if (rl == 0u) {
        const float sc = QSA_SCORE_SCALE * (__builtin_fmaxf(0.0f, s0) + __builtin_fmaxf(0.0f, s1) +
                                            __builtin_fmaxf(0.0f, s2) + __builtin_fmaxf(0.0f, s3));
        scores[b + 16u] = sc;
        __atomic_fetch_add(&qsa_shist[__builtin_bit_cast(u32, sc) >> 20], 1u, __ATOMIC_RELAXED);
      }
    }
  }
  for (; bb < b1; bb += 16u) {
    const u32 b = bb + hl;
    const h8 kv = b < b1 ? __builtin_nontemporal_load((const G h8 *)(k_pool + (unsigned long)b * 128ul + 8ul * rl)) : (h8)(0.0f);
    const f32x4 k0 = {(float)kv[0], (float)kv[1], (float)kv[2], (float)kv[3]};
    const f32x4 k1 = {(float)kv[4], (float)kv[5], (float)kv[6], (float)kv[7]};
    const f32x4 p0 = q0a * k0 + q0b * k1;
    const f32x4 p1 = q1a * k0 + q1b * k1;
    const f32x4 p2 = q2a * k0 + q2b * k1;
    const f32x4 p3 = q3a * k0 + q3b * k1;
    const float s0 = av_h16_sum((p0[0] + p0[1]) + (p0[2] + p0[3]));
    const float s1 = av_h16_sum((p1[0] + p1[1]) + (p1[2] + p1[3]));
    const float s2 = av_h16_sum((p2[0] + p2[1]) + (p2[2] + p2[3]));
    const float s3 = av_h16_sum((p3[0] + p3[1]) + (p3[2] + p3[3]));
    if (rl == 0u && b < b1) {
      const float sc = QSA_SCORE_SCALE * (__builtin_fmaxf(0.0f, s0) + __builtin_fmaxf(0.0f, s1) +
                                          __builtin_fmaxf(0.0f, s2) + __builtin_fmaxf(0.0f, s3));
      scores[b] = sc;
      __atomic_fetch_add(&qsa_shist[__builtin_bit_cast(u32, sc) >> 20], 1u, __ATOMIC_RELAXED);
    }
  }
  lbarrier();

#pragma unroll
  for (u32 i = 0; i < 8u; i++) {
    const u32 idx = t_id + 256u * i;
    const u32 v = qsa_shist[idx];
    if (v) __scoped_atomic_fetch_add(&hist1[idx], v, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
  }
}

/* Kernel 2B: Batched Multi-Token QSA Scoring via FP16 WMMA (86v, 32 KB XOR-LDS, w=16 -> 2 WGs/CU!). */
static LDS f16 qsa_klds[128][128] __attribute__((aligned(16))); /* 32,768 B */

KERNEL ie_qsa_score_mt(const G f16 *q_rot, const G f16 *k_pool, G float *scores,
                       u32 T, u32 pos0, u32 score_stride, u32 n_pool_max, u32 nsplit, u32 is_tree) {
  const u32 ntile = __builtin_amdgcn_readfirstlane((T + 15u) >> 4);
  const u32 qt = __builtin_amdgcn_readfirstlane(wgid() % ntile);
  const u32 sg = __builtin_amdgcn_readfirstlane(wgid() / ntile);
  const u32 t0 = __builtin_amdgcn_readfirstlane(qt * 16u);
  const u32 t_id = tid();
  const u32 w = __builtin_amdgcn_readfirstlane(t_id >> 5);
  const u32 l = t_id & 31u;
  const u32 hl = l >> 4, rl = l & 15u;

  const u32 tq = t0 + rl < T ? t0 + rl : T - 1u;
  const u32 ntiles_k = __builtin_amdgcn_readfirstlane((n_pool_max + 127u) >> 7);
  const u32 t_per_wg = __builtin_amdgcn_readfirstlane((ntiles_k + nsplit - 1u) / nsplit);
  const u32 b0 = __builtin_amdgcn_readfirstlane(sg * t_per_wg * 128u);
  const u32 b1_raw = __builtin_amdgcn_readfirstlane(b0 + t_per_wg * 128u);
  const u32 b1 = __builtin_amdgcn_readfirstlane(b1_raw < n_pool_max ? b1_raw : n_pool_max);
  const u32 p_tree_lim = __builtin_amdgcn_readfirstlane(pos0 >> 2);
  const v8f zero = (v8f)(0.0f);

  for (u32 kb = b0; kb < b1; kb += 128u) {
    const u32 c = l & 15u;
    const u32 r_sub = l >> 4;
#pragma unroll 2
    for (u32 ri = 0; ri < 8u; ri++) {
      const u32 r = 16u * w + 2u * ri + r_sub;
      const u32 b_idx = kb + r;
      const u32x4 kv = b_idx < b1 ? *(const G u32x4 *)(k_pool + (unsigned long)b_idx * 128ul + 8ul * c) : (u32x4)(0u);
      *(LDSP u32x4 *)(qsa_klds[r] + 8u * (c ^ (r & 7u))) = kv;
    }
    lbarrier();

    const u32 rw = 16u * w + rl;
    const u32 b_out = kb + rw;
    if (kb + 16u * w < b1) {
      v8f tot = zero;
#pragma unroll 1
      for (u32 h = 0; h < 4u; h++) {
        const G f16 *qp = q_rot + ((unsigned long)tq * 4ul + h) * 128ul;
        v8f acc = zero;
#pragma unroll
        for (u32 ks = 0; ks < 8u; ks++) {
          iwc_u4 q4 = __builtin_bit_cast(iwc_u4, *(const G h8 *)(qp + 16u * ks + 8u * hl));
          const iwc_h16 qk = __builtin_bit_cast(iwc_h16, iwc_ab4(q4));
          const h8 ka = *(const LDSP h8 *)(qsa_klds[rw] + 8u * ((2u * ks) ^ (rw & 7u)));
          const h8 kb2 = *(const LDSP h8 *)(qsa_klds[rw] + 8u * ((2u * ks + 1u) ^ (rw & 7u)));
          const iwc_h16 kk = __builtin_shufflevector(ka, kb2, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
          acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(qk, kk, acc);
          __asm__ volatile("" : "+v"(acc));
        }
#pragma unroll
        for (u32 v = 0; v < 8u; v++) tot[v] += __builtin_fmaxf(0.0f, acc[v]);
      }
      if (b_out < b1) {
#pragma unroll
        for (u32 v = 0; v < 8u; v++) {
          const u32 t_idx = t0 + 2u * v + hl;
          if (t_idx < T) {
            const u32 lim = is_tree ? p_tree_lim : ((pos0 + t_idx + 1u) >> 2);
            if (b_out < lim) scores[(unsigned long)t_idx * score_stride + b_out] = tot[v] * QSA_SCORE_SCALE;
          }
        }
      }
    }
    lbarrier();
  }
}

/* Kernel 3A: Pass-1 2048-bin Radix-11 Histogram for T > 1 (T * nw WGs). */
static LDS u32 qsa_thist[2048]; /* 8,192 B */

KERNEL ie_qsa_topk_p1(const G float *scores, G u32 *hist1, u32 T, u32 pos0,
                      u32 score_stride, u32 nw, u32 is_tree) {
  const u32 t = __builtin_amdgcn_readfirstlane(wgid() / nw);
  const u32 sw = __builtin_amdgcn_readfirstlane(wgid() % nw);
  const u32 t_id = tid();
  const u32 n_pool = __builtin_amdgcn_readfirstlane(is_tree ? (pos0 >> 2) : ((pos0 + t + 1u) >> 2));
#pragma unroll
  for (u32 i = 0; i < 8u; i++) qsa_thist[t_id + 256u * i] = 0u;
  lbarrier();

  const u32 per_wg = (n_pool + nw - 1u) / nw;
  const u32 b0 = sw * per_wg;
  const u32 b1 = b0 + per_wg < n_pool ? b0 + per_wg : n_pool;
  const G float *sr = scores + (unsigned long)t * score_stride;
  for (u32 b = b0 + t_id; b < b1; b += 256u) {
    const u32 bin = __builtin_bit_cast(u32, sr[b]) >> 20;
    __atomic_fetch_add(&qsa_thist[bin], 1u, __ATOMIC_RELAXED);
  }
  lbarrier();

  G u32 *hdst = hist1 + (unsigned long)t * 2048ul;
#pragma unroll
  for (u32 i = 0; i < 8u; i++) {
    const u32 idx = t_id + 256u * i;
    const u32 v = qsa_thist[idx];
    if (v) __scoped_atomic_fetch_add(&hdst[idx], v, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
  }
}

/* Kernel 3B: Find Radix-11 cutoff c1 per token + self-clean hist1[t] to 0. Grid: T WGs. */
static LDS u32 qsa_c1_buf[2048];
static LDS u32 qsa_c1_wsum[8];

KERNEL ie_qsa_topk_cut1(G u32 *hist1, G u32 *meta, u32 T, u32 pos0, u32 top_b, u32 is_tree) {
  const u32 t = __builtin_amdgcn_readfirstlane(wgid());
  const u32 t_id = tid();
  const u32 w = __builtin_amdgcn_readfirstlane(t_id >> 5);
  const u32 l = t_id & 31u;
  G u32 *hsrc = hist1 + (unsigned long)t * 2048ul;
#pragma unroll
  for (u32 i = 0; i < 8u; i++) {
    const u32 idx = t_id + 256u * i;
    qsa_c1_buf[idx] = hsrc[idx];
    hsrc[idx] = 0u;
  }
  lbarrier();

  const u32 n_pool = __builtin_amdgcn_readfirstlane(is_tree ? (pos0 >> 2) : ((pos0 + t + 1u) >> 2));
  if (n_pool <= top_b) {
    if (t_id == 0u) {
      meta[4u * t + 0u] = 0u;
      meta[4u * t + 1u] = 0u;
      meta[4u * t + 2u] = 0u;
      meta[4u * t + 3u] = n_pool;
    }
    return;
  }

  u32 wtot = 0u;
  const u32 rev_base = 2047u - 256u * w;
#pragma unroll
  for (u32 i = 0; i < 8u; i++) wtot += qsa_c1_buf[rev_base - (32u * i + l)];
  wtot = wave_tree_u(wtot);
  if (l == 0u) qsa_c1_wsum[w] = wtot;
  lbarrier();

  if (t_id == 0u) {
    u32 acc = 0u, cw = 0u;
    for (u32 wi = 0; wi < 8u; wi++) {
      if (acc + qsa_c1_wsum[wi] >= top_b) { cw = wi; break; }
      acc += qsa_c1_wsum[wi];
    }
    u32 c1 = 0u;
    const u32 start = 2047u - 256u * cw;
    for (u32 k = 0; k < 256u; k++) {
      const u32 bin = start - k;
      const u32 cnt = qsa_c1_buf[bin];
      if (acc + cnt >= top_b) { c1 = bin; break; }
      acc += cnt;
    }
    meta[4u * t + 0u] = c1;
    meta[4u * t + 1u] = 0u;
    meta[4u * t + 2u] = 0u;
    meta[4u * t + 3u] = top_b;
  }
}

/* Kernel 3C: Multi-WG Gather of > c1 directly into sel_idx and == c1 into cand[4096]. Grid: T * nw WGs. */
#define QSA_CAND_CAP 4096u
KERNEL ie_qsa_topk_gather(const G float *scores, G u32 *meta, G u32 *sel_idx, G u32 *cand_u, G u32 *cand_b,
                          u32 T, u32 pos0, u32 score_stride, u32 top_b, u32 nw, u32 is_tree) {
  const u32 t = __builtin_amdgcn_readfirstlane(wgid() / nw);
  const u32 sw = __builtin_amdgcn_readfirstlane(wgid() % nw);
  const u32 t_id = tid();
  const u32 n_pool = __builtin_amdgcn_readfirstlane(is_tree ? (pos0 >> 2) : ((pos0 + t + 1u) >> 2));
  if (n_pool <= top_b) return;
  const u32 c1 = __builtin_amdgcn_readfirstlane(meta[4u * t + 0u]);
  const u32 per_wg = (n_pool + nw - 1u) / nw;
  const u32 b0 = sw * per_wg;
  const u32 b1 = b0 + per_wg < n_pool ? b0 + per_wg : n_pool;
  const G float *sr = scores + (unsigned long)t * score_stride;
  G u32 *sdst = sel_idx + (unsigned long)t * top_b;
  G u32 *cudst = cand_u + (unsigned long)t * QSA_CAND_CAP;
  G u32 *cbdst = cand_b + (unsigned long)t * QSA_CAND_CAP;
  for (u32 b = b0 + t_id; b < b1; b += 256u) {
    const u32 u = __builtin_bit_cast(u32, sr[b]);
    const u32 hi = u >> 20;
    if (hi > c1) {
      const u32 pos_o = __scoped_atomic_fetch_add(&meta[4u * t + 1u], 1u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
      if (pos_o < top_b) sdst[pos_o] = b;
    } else if (hi == c1) {
      const u32 ci = __scoped_atomic_fetch_add(&meta[4u * t + 2u], 1u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
      if (ci < QSA_CAND_CAP) cudst[ci] = u, cbdst[ci] = b;
    }
  }
}

/* Kernel 3D: Exact Finish Top-K (fast <=4096 cand path + zero-overflow fallback for >4096 ties) + Bitonic Sort. */
static LDS u32 qsa_fhist[2048];
static LDS u32 qsa_fsel[512];
static LDS u32 qsa_fmeta[8];

KERNEL ie_qsa_topk_fin(const G float *scores, G u32 *meta, G u32 *sel_idx, const G u32 *cand_u, const G u32 *cand_b,
                       u32 T, u32 pos0, u32 score_stride, u32 top_b, u32 is_tree) {
  const u32 t = __builtin_amdgcn_readfirstlane(wgid());
  const u32 t_id = tid();
  const u32 n_pool = __builtin_amdgcn_readfirstlane(is_tree ? (pos0 >> 2) : ((pos0 + t + 1u) >> 2));
  G u32 *sdst = sel_idx + (unsigned long)t * top_b;

  if (n_pool <= top_b) {
    for (u32 i = t_id; i < n_pool; i += 256u) sdst[i] = i;
    return;
  }

  const u32 c1 = __builtin_amdgcn_readfirstlane(meta[4u * t + 0u]);
  const u32 out0 = __builtin_amdgcn_readfirstlane(meta[4u * t + 1u]);
  const u32 n_cand = __builtin_amdgcn_readfirstlane(meta[4u * t + 2u]);

  for (u32 i = t_id; i < out0; i += 256u) qsa_fsel[i] = sdst[i];
  if (t_id == 0u) qsa_fmeta[2] = out0, qsa_fmeta[3] = 0u, qsa_fmeta[4] = 0u;
  lbarrier();

  if (out0 < top_b) {
    const int fast = __builtin_amdgcn_readfirstlane(n_cand <= QSA_CAND_CAP);
    const G u32 *cu = cand_u + (unsigned long)t * QSA_CAND_CAP;
    const G u32 *cb = cand_b + (unsigned long)t * QSA_CAND_CAP;
    const G float *sr = scores + (unsigned long)t * score_stride;

#pragma unroll
    for (u32 i = 0; i < 8u; i++) qsa_fhist[t_id + 256u * i] = 0u;
    lbarrier();
    if (fast) {
      for (u32 i = t_id; i < n_cand; i += 256u)
        __atomic_fetch_add(&qsa_fhist[(cu[i] >> 9) & 2047u], 1u, __ATOMIC_RELAXED);
    } else {
      for (u32 b = t_id; b < n_pool; b += 256u) {
        const u32 u = __builtin_bit_cast(u32, sr[b]);
        if ((u >> 20) == c1) __atomic_fetch_add(&qsa_fhist[(u >> 9) & 2047u], 1u, __ATOMIC_RELAXED);
      }
    }
    lbarrier();
    if (t_id == 0u) {
      u32 rem = top_b - qsa_fmeta[2], c2 = 0u;
      for (int k = 2047; k >= 0; k--) {
        const u32 cnt = qsa_fhist[k];
        if (cnt >= rem) { c2 = (u32)k; break; }
        rem -= cnt;
      }
      qsa_fmeta[0] = c2;
    }
    lbarrier();
    const u32 c2 = __builtin_amdgcn_readfirstlane(qsa_fmeta[0]);

#pragma unroll
    for (u32 i = 0; i < 2u; i++) qsa_fhist[t_id + 256u * i] = 0u;
    lbarrier();
    if (fast) {
      for (u32 i = t_id; i < n_cand; i += 256u) {
        const u32 u = cu[i];
        const u32 m = (u >> 9) & 2047u;
        if (m > c2) {
          const u32 p = __atomic_fetch_add(&qsa_fmeta[2], 1u, __ATOMIC_RELAXED);
          if (p < top_b) qsa_fsel[p] = cb[i];
        } else if (m == c2) {
          __atomic_fetch_add(&qsa_fhist[u & 511u], 1u, __ATOMIC_RELAXED);
        }
      }
    } else {
      for (u32 b = t_id; b < n_pool; b += 256u) {
        const u32 u = __builtin_bit_cast(u32, sr[b]);
        if ((u >> 20) == c1) {
          const u32 m = (u >> 9) & 2047u;
          if (m > c2) {
            const u32 p = __atomic_fetch_add(&qsa_fmeta[2], 1u, __ATOMIC_RELAXED);
            if (p < top_b) qsa_fsel[p] = b;
          } else if (m == c2) {
            __atomic_fetch_add(&qsa_fhist[u & 511u], 1u, __ATOMIC_RELAXED);
          }
        }
      }
    }
    lbarrier();
    if (t_id == 0u) {
      const u32 cur_o = qsa_fmeta[2];
      u32 rem = cur_o < top_b ? top_b - cur_o : 0u;
      u32 c3 = 0u, n_gt3 = 0u;
      for (int k = 511; k >= 0; k--) {
        const u32 cnt = qsa_fhist[k];
        if (cnt >= rem) { c3 = (u32)k; break; }
        rem -= cnt;
        n_gt3 += cnt;
      }
      qsa_fmeta[1] = c3;
      qsa_fmeta[5] = cur_o + n_gt3;
      qsa_fmeta[6] = (cur_o + n_gt3 < top_b) ? (top_b - (cur_o + n_gt3)) : 0u;
    }
    lbarrier();

    if (qsa_fmeta[2] < top_b) {
      const u32 c3 = __builtin_amdgcn_readfirstlane(qsa_fmeta[1]);
      const u32 base_gt = __builtin_amdgcn_readfirstlane(qsa_fmeta[2]);
      const u32 tie_base = __builtin_amdgcn_readfirstlane(qsa_fmeta[5]);
      const u32 tie_need = __builtin_amdgcn_readfirstlane(qsa_fmeta[6]);
      const u32 prefix21 = (c1 << 11) | c2;
      if (fast) {
        for (u32 i = t_id; i < n_cand; i += 256u) {
          const u32 u = cu[i];
          if ((u >> 9) == prefix21) {
            const u32 lo = u & 511u;
            if (lo > c3) {
              const u32 p = base_gt + __atomic_fetch_add(&qsa_fmeta[3], 1u, __ATOMIC_RELAXED);
              if (p < top_b) qsa_fsel[p] = cb[i];
            } else if (lo == c3) {
              const u32 ti = __atomic_fetch_add(&qsa_fmeta[4], 1u, __ATOMIC_RELAXED);
              if (ti < tie_need) qsa_fsel[tie_base + ti] = cb[i];
            }
          }
        }
      } else {
        for (u32 b = t_id; b < n_pool; b += 256u) {
          const u32 u = __builtin_bit_cast(u32, sr[b]);
          if ((u >> 9) == prefix21) {
            const u32 lo = u & 511u;
            if (lo > c3) {
              const u32 p = base_gt + __atomic_fetch_add(&qsa_fmeta[3], 1u, __ATOMIC_RELAXED);
              if (p < top_b) qsa_fsel[p] = b;
            } else if (lo == c3) {
              const u32 ti = __atomic_fetch_add(&qsa_fmeta[4], 1u, __ATOMIC_RELAXED);
              if (ti < tie_need) qsa_fsel[tie_base + ti] = b;
            }
          }
        }
      }
      lbarrier();
    }
  }

  for (u32 i = top_b + t_id; i < 512u; i += 256u) qsa_fsel[i] = 0xFFFFFFFFu;
  lbarrier();

  for (u32 k = 2u; k <= 512u; k <<= 1) {
    for (u32 j = k >> 1; j > 0u; j >>= 1) {
      const u32 i0 = ((t_id & ~(j - 1u)) << 1) | (t_id & (j - 1u));
      const u32 ixj = i0 ^ j;
      const u32 a = qsa_fsel[i0], b = qsa_fsel[ixj];
      const int asc = (i0 & k) == 0u;
      if ((asc && a > b) || (!asc && a < b)) {
        qsa_fsel[i0] = b;
        qsa_fsel[ixj] = a;
      }
      lbarrier();
    }
  }

  for (u32 i = t_id; i < top_b; i += 256u) sdst[i] = qsa_fsel[i];
}

/* Kernel 4: Unified Sparse Gather Attention (169v, 8.3 KB LDS, 0sp, 0scr, w=8 -> 2 WGs/CU!). */
static LDS float dsa_q[8][256] __attribute__((aligned(16))); /* 8,192 B */
static LDS float dsa_m[8];
static LDS float dsa_l[8];
static LDS u32 dsa_tr_k[16];
static LDS u32 dsa_last_wg;

static inline __attribute__((always_inline)) void dsa_step_h8(
    u32 l, h8 kv, h8 vv, float m[8], float ls[8], f32x4 o0[8], f32x4 o1[8]) {
  const f32x4 k0 = {(float)kv[0], (float)kv[1], (float)kv[2], (float)kv[3]};
  const f32x4 k1 = {(float)kv[4], (float)kv[5], (float)kv[6], (float)kv[7]};
  const f32x4 v0 = {(float)vv[0], (float)vv[1], (float)vv[2], (float)vv[3]};
  const f32x4 v1 = {(float)vv[4], (float)vv[5], (float)vv[6], (float)vv[7]};
#pragma unroll
  for (u32 h = 0; h < 8u; h++) {
    const f32x4 q0 = *(const LDSP f32x4 *)(dsa_q[h] + 8u * l);
    const f32x4 q1 = *(const LDSP f32x4 *)(dsa_q[h] + 8u * l + 4u);
    const f32x4 d = q0 * k0 + q1 * k1;
    const float s = ad_wsum((d[0] + d[1]) + (d[2] + d[3]));
    const float mn = __builtin_fmaxf(m[h], s);
    const float a = ls[h] > 0.0f ? __builtin_expf(m[h] - mn) : 0.0f;
    const float b = __builtin_expf(s - mn);
    m[h] = mn;
    ls[h] = __builtin_fmaf(ls[h], a, b);
    o0[h] = o0[h] * a + v0 * b;
    o1[h] = o1[h] * a + v1 * b;
  }
}

KERNEL ie_attn_dsa_tok(const G float *q, const G kvt *kc, const G kvt *vc, const G u32 *sel_idx,
                       G float *part, G float *out, u32 pos0, u32 n_head, u32 n_kv, u32 T,
                       u32 top_b, u32 nsplit, G u32 *count, G u8 *oq, const G float *gate,
                       u32 gstride, u32 qs, u32 os, u32 oqs, u32 gs, const G u8 *tr) {
  const u32 t_rel = __builtin_amdgcn_readfirstlane(wgid() % T);
  const u32 kh = __builtin_amdgcn_readfirstlane((wgid() / T) % n_kv);
  const u32 sg = __builtin_amdgcn_readfirstlane(wgid() / (T * n_kv));
  const u32 t_id = tid();
  const u32 w = __builtin_amdgcn_readfirstlane(t_id >> 5);
  const u32 l = t_id & 31u;

  const G float *qt = (const G float *)((const G u8 *)q + (unsigned long)t_rel * qs);
#pragma unroll
  for (u32 h = 0; h < 8u; h++) {
    dsa_q[h][t_id] = qt[(unsigned long)(kh * 8u + h) * 256ul + t_id] * 0.0625f;
  }

  u32 anc_cnt = 0u;
  if (tr) {
    if (t_id == 0u) {
      const u32 anc = (u32)tr[336u + 2u * t_rel] | ((u32)tr[337u + 2u * t_rel] << 8) | 1u;
      u32 cnt = 0u;
      for (u32 bit = 0; bit < T; bit++)
        if ((anc >> bit) & 1u) dsa_tr_k[cnt++] = pos0 + bit;
      dsa_last_wg = cnt;
    }
    lbarrier();
    anc_cnt = __builtin_amdgcn_readfirstlane(dsa_last_wg);
  } else {
    lbarrier();
  }

  const u32 p_tok = pos0 + t_rel;
  const u32 n_pool_t = tr ? (pos0 >> 2) : ((p_tok + 1u) >> 2);
  const u32 n_sel = n_pool_t < top_b ? n_pool_t : top_b;
  const u32 tail_beg = 4u * n_pool_t;
  const u32 ptail_n = tr ? (pos0 - tail_beg) : ((p_tok + 1u) - tail_beg);
  const u32 n_tail_all = ptail_n + anc_cnt;

  const u32 b_per_wg = (n_sel + nsplit - 1u) / nsplit;
  const u32 wb0 = sg * b_per_wg;
  const u32 wb1 = wb0 + b_per_wg < n_sel ? wb0 + b_per_wg : n_sel;
  const u32 nb_wg = wb1 > wb0 ? wb1 - wb0 : 0u;
  const u32 b_per_w = (nb_wg + 7u) >> 3;
  const u32 bi0 = wb0 + w * b_per_w;
  const u32 bi1 = bi0 + b_per_w < wb1 ? bi0 + b_per_w : wb1;

  f32x4 o0[8], o1[8];
  float m[8], ls[8];
#pragma unroll
  for (u32 h = 0; h < 8u; h++) {
    o0[h] = (f32x4){0.0f, 0.0f, 0.0f, 0.0f};
    o1[h] = (f32x4){0.0f, 0.0f, 0.0f, 0.0f};
    m[h] = -__builtin_inff();
    ls[h] = 0.0f;
  }

  const unsigned long row_stride = (unsigned long)n_kv * 256ul;
  const unsigned long head_off = (unsigned long)kh * 256ul + 8ul * l;
  const G u32 *sel = sel_idx + (unsigned long)t_rel * top_b;

  for (u32 bi = bi0; bi < bi1; bi++) {
    const u32 kbase = 4u * sel[bi];
#pragma unroll 1
    for (u32 sub = 0; sub < 4u; sub += 2u) {
      const unsigned long o_base = (unsigned long)(kbase + sub) * row_stride + head_off;
      const h8 kr0 = *(const G h8 *)(kc + o_base);
      const h8 vr0 = *(const G h8 *)(vc + o_base);
      const h8 kr1 = *(const G h8 *)(kc + o_base + row_stride);
      const h8 vr1 = *(const G h8 *)(vc + o_base + row_stride);
      dsa_step_h8(l, kr0, vr0, m, ls, o0, o1);
      dsa_step_h8(l, kr1, vr1, m, ls, o0, o1);
    }
  }

  if (sg + 1u == nsplit && w == 7u && n_tail_all > 0u) {
#pragma unroll 1
    for (u32 ti = 0; ti < n_tail_all; ti++) {
      const u32 kp = ti < ptail_n ? (tail_beg + ti) : dsa_tr_k[ti - ptail_n];
      const unsigned long off = (unsigned long)kp * row_stride + head_off;
      const h8 kr = *(const G h8 *)(kc + off);
      const h8 vr = *(const G h8 *)(vc + off);
      dsa_step_h8(l, kr, vr, m, ls, o0, o1);
    }
  }

  lbarrier();
  /* Unified #pragma unroll reduction (100% constant h=0..7 indices -> 0 stack/scratch on all ROCm LLVM versions!) */
#pragma unroll
  for (u32 h = 0; h < 8u; h++) {
    if (l == 0u) dsa_m[w] = m[h], dsa_l[w] = ls[h];
    *(LDSP f32x4 *)(dsa_q[w] + 8u * l) = o0[h];
    *(LDSP f32x4 *)(dsa_q[w] + 8u * l + 4u) = o1[h];
    lbarrier();
    float M = dsa_m[0];
#pragma unroll
    for (u32 x = 1; x < 8u; x++) M = __builtin_fmaxf(M, dsa_m[x]);
    float L = 0.0f, od = 0.0f;
#pragma unroll
    for (u32 x = 0; x < 8u; x++) {
      const float wt = dsa_l[x] > 0.0f ? __builtin_expf(dsa_m[x] - M) : 0.0f;
      L += dsa_l[x] * wt;
      od = __builtin_fmaf(dsa_q[x][t_id], wt, od);
    }
    const u32 gh = kh * 8u + h;
    if (nsplit == 1u) {
      lbarrier();
      dsa_q[0][t_id] = od / L;
      lbarrier();
      if (w == 0u) {
        G float *ox = out ? (G float *)((G u8 *)out + (unsigned long)t_rel * os) + (unsigned long)gh * 256ul : (G float *)0;
        G u8 *oqx = oq ? oq + (unsigned long)t_rel * oqs : oq;
        const G float *gxh = gate ? (const G float *)((const G u8 *)gate + (unsigned long)t_rel * gs) + (unsigned long)gh * gstride : gate;
#pragma unroll
        for (u32 i = 0; i < 8u; i++) {
          float o = dsa_q[0][32u * i + l];
          if (gxh) o = o * sigmoidf(gxh[32u * i + l]);
          if (ox) ox[32u * i + l] = o;
          if (oqx) quant_wave(o, gh * 8u + i, oqx, n_head * 8u);
        }
      }
    } else {
      G float *pp = part + (((unsigned long)t_rel * n_head + gh) * nsplit + sg) * AL_PSZ;
      pp[4u + t_id] = od;
      if (t_id == 0u) pp[0] = M, pp[1] = L;
    }
    lbarrier();
  }
  if (nsplit == 1u) return;

  const u32 cid = t_rel * n_kv + kh;
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
  barrier();
  if (t_id == 0u) {
    dsa_last_wg = __scoped_atomic_fetch_add(&count[cid], 1u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE) + 1u == nsplit;
  }
  barrier();
  if (!dsa_last_wg) return;
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
  if (t_id == 0u) count[cid] = 0u;

  const u32 gh = kh * 8u + w;
  const G float *pb = part + ((unsigned long)t_rel * n_head + gh) * nsplit * AL_PSZ;
  G float *ox = out ? (G float *)((G u8 *)out + (unsigned long)t_rel * os) + (unsigned long)gh * 256ul : (G float *)0;
  G u8 *oqx = oq ? oq + (unsigned long)t_rel * oqs : oq;
  const G float *gxh = gate ? (const G float *)((const G u8 *)gate + (unsigned long)t_rel * gs) + (unsigned long)gh * gstride : gate;
  float M2, L2;
  f32x4 a0, a1;
  al_msum(pb, nsplit, &M2, &L2, &a0, &a1);
  al_final(a0, a1, L2, ox, oqx, gxh, gh * 8u, n_head * 8u, dsa_q[w]);
}
#endif

/* ----------------------------------------------------------------- qwen35 */

/* Full attention, before the attention: workgroup g < nq: query head g, at
 * qkv + g * 2 hd (q of [q | gate]); nq <= g < nq + nkv: key head g - nq,
 * at qkv + 2 nq hd + (g - nq) hd; then nkv workgroups copy the value heads.
 * A q or k head: y = rmsnorm(x) * w (hd <= 256 values, thread t holds value
 * t), then RoPE of the first nrot values (pairs (i, i + nrot/2)); q goes to
 * qo + g * hd, k to the cache kc. */
static LDS float qk_buf[256];
KERNEL ie_qkn_rope_kv(const G float *qkv, G float *qo, G kvt *kc, G kvt *vc, const G float *qw, const G float *kw,
                      const G float *cs, const G float *sn, u32 nq, u32 nkv, u32 hd, u32 nrot, float eps, u32 ins,
                      u32 qos, u32 qstr) {
  /* token y of a multi-token launch: position + y (KV rows and RoPE tables) */
  qkv = TOKC(qkv, ins), qo = TOK(qo, qos);
#ifdef IE_KV_QUANT
  G u8 *kc8 = TOK((G u8 *)kc, nkv * KVR(hd)), *vc8 = TOK((G u8 *)vc, nkv * KVR(hd));
#else
  kc = TOK(kc, nkv * hd * (u32)sizeof(kvt)), vc = TOK(vc, nkv * hd * (u32)sizeof(kvt));
#endif
  cs = TOKC(cs, (nrot >> 1) * 4u), sn = TOKC(sn, (nrot >> 1) * 4u);
  const u32 g = wgid(), t = tid();
  if (g >= nq + nkv) { /* value head */
    const u32 h = g - nq - nkv;
#ifdef IE_KV_QUANT
    kvq_store(t < hd ? qkv[nq * qstr + nkv * hd + h * hd + t] : 0.0f, vc8 + h * KVR(hd), hd, t);
#else
    if (t < hd) vc[h * hd + t] = qkv[nq * qstr + nkv * hd + h * hd + t];
#endif
    return;
  }
  const int is_k = g >= nq;
  const u32 h = is_k ? g - nq : g;
  const G float *src = is_k ? qkv + nq * qstr + h * hd : qkv + h * qstr;
  const G float *w = is_k ? kw : qw;
  const float x = t < hd ? src[t] : 0.0f;
  const float ss = wg_sum(x * x);
  const float y = x * (1.0f / __builtin_sqrtf(ss / (float)hd + eps)) * (t < hd ? w[t] : 0.0f);
  if (t < hd) qk_buf[t] = y;
  barrier();
  float r = y;
  const u32 h2 = nrot >> 1;
  if (t < nrot) {
    const u32 i = t < h2 ? t : t - h2;
    const float a = qk_buf[i], b = qk_buf[i + h2];
    r = t < h2 ? a * cs[i] - b * sn[i] : a * sn[i] + b * cs[i];
  }
#ifdef IE_KV_QUANT
  if (is_k) kvq_store(t < hd ? r : 0.0f, kc8 + h * KVR(hd), hd, t);
  else if (t < hd) qo[h * hd + t] = r;
#else
  if (t < hd) {
    if (is_k) kc[h * hd + t] = (kvt)r;
    else qo[h * hd + t] = r;
  }
#endif
}

/* The rotated KV cache (IE_KV_ROT=1, any cache format): q, k and v of a head go through the normalized Walsh-Hadamard
 * transform H (hd = 32 .. 256, a power of two; H is orthogonal and its own inverse) before the cache and the attention,
 * so q . k is unchanged and the outliers of a head spread over all its values before quantization. The attention then
 * yields H o; ie_attn_unrot applies H again, then the gate and the Q8 copy. Thread t holds value t; every thread of the
 * workgroup calls it (barriers). buf: hd floats of LDS. */
static inline float wht_wg(float r, u32 t, u32 hd, LDSP float *buf) {
  for (u32 s = 1u; s < 32u; s <<= 1) { /* within a wave */
    const float o = shfl_xor_f(r, s);
    r = (t & s) ? o - r : r + o;
  }
  for (u32 s = 32u; s < hd; s <<= 1) { /* across waves */
    barrier();
    if (t < hd) buf[t] = r;
    barrier();
    const float o = t < hd ? buf[t ^ s] : 0.0f;
    r = (t & s) ? o - r : r + o;
  }
  return r * (1.0f / __builtin_sqrtf((float)hd));
}

/* -DIE_KV_FAKE_V4 (experiment, q8 build only): IE_KV_ROT=1 rotates v alone, rounds it to the 4-bit cache's grid (the
 * same d and m as kvq_store of the 4-bit build) and stores that in the q8 cache; q and k stay as without IE_KV_ROT.
 * The quality of 8-bit K with rotated 4-bit V, before a real mixed format exists. */
#if defined(IE_KV_FAKE_V4) && defined(IE_KV_Q8)
#define ROT_QK 0
static inline float fake_q4(float v) { /* every lane of the wave calls it */
  float mx = v, mn = v;
  for (u32 k = 16u; k >= 1u; k >>= 1) mx = __builtin_fmaxf(mx, shfl_xor_f(mx, k)), mn = __builtin_fminf(mn, shfl_xor_f(mn, k));
  const f16 dh = (f16)((mx - mn) / 15.0f), mh = (f16)mn;
  const float d = (float)dh, m = (float)mh;
  int qi = d != 0.0f ? (int)__builtin_roundf((v - m) / d) : 0;
  qi = qi > 15 ? 15 : qi < 0 ? 0 : qi;
  return __builtin_fmaf((float)qi, d, m);
}
#else
#define ROT_QK 1
#define fake_q4(v) (v)
#endif

/* ie_qkn_rope_kv with q, k and v rotated (wht_wg) after RoPE. */
KERNEL ie_qkn_rope_kv_rot(const G float *qkv, G float *qo, G kvt *kc, G kvt *vc, const G float *qw, const G float *kw,
                          const G float *cs, const G float *sn, u32 nq, u32 nkv, u32 hd, u32 nrot, float eps, u32 ins,
                          u32 qos, u32 qstr) {
  qkv = TOKC(qkv, ins), qo = TOK(qo, qos);
#ifdef IE_KV_QUANT
  G u8 *kc8 = TOK((G u8 *)kc, nkv * KVR(hd)), *vc8 = TOK((G u8 *)vc, nkv * KVR(hd));
#else
  kc = TOK(kc, nkv * hd * (u32)sizeof(kvt)), vc = TOK(vc, nkv * hd * (u32)sizeof(kvt));
#endif
  cs = TOKC(cs, (nrot >> 1) * 4u), sn = TOKC(sn, (nrot >> 1) * 4u);
  const u32 g = wgid(), t = tid();
  if (g >= nq + nkv) { /* value head */
    const u32 h = g - nq - nkv;
    const float v = fake_q4(wht_wg(t < hd ? qkv[nq * qstr + nkv * hd + h * hd + t] : 0.0f, t, hd, qk_buf));
#ifdef IE_KV_QUANT
    kvq_store(t < hd ? v : 0.0f, vc8 + h * KVR(hd), hd, t);
#else
    if (t < hd) vc[h * hd + t] = (kvt)v;
#endif
    return;
  }
  const int is_k = g >= nq;
  const u32 h = is_k ? g - nq : g;
  const G float *src = is_k ? qkv + nq * qstr + h * hd : qkv + h * qstr;
  const G float *w = is_k ? kw : qw;
  const float x = t < hd ? src[t] : 0.0f;
  const float ss = wg_sum(x * x);
  const float y = x * (1.0f / __builtin_sqrtf(ss / (float)hd + eps)) * (t < hd ? w[t] : 0.0f);
  if (t < hd) qk_buf[t] = y;
  barrier();
  float r = y;
  const u32 h2 = nrot >> 1;
  if (t < nrot) {
    const u32 i = t < h2 ? t : t - h2;
    const float a = qk_buf[i], b = qk_buf[i + h2];
    r = t < h2 ? a * cs[i] - b * sn[i] : a * sn[i] + b * cs[i];
  }
  if (ROT_QK) r = wht_wg(r, t, hd, qk_buf); /* its first barrier: every thread has read qk_buf */
#ifdef IE_KV_QUANT
  if (is_k) kvq_store(t < hd ? r : 0.0f, kc8 + h * KVR(hd), hd, t);
  else if (t < hd) qo[h * hd + t] = r;
#else
  if (t < hd) {
    if (is_k) kc[h * hd + t] = (kvt)r;
    else qo[h * hd + t] = r;
  }
#endif
}

/* After an attention of the rotated cache (run without gate and Q8 copy): workgroup h (grid y: token) takes head h of
 * out (H o), applies H, the gate (gate: NULL for none) and writes out and its Q8 copy (oq: NULL for none). os, gs,
 * oqs: the byte strides of a token. */
KERNEL ie_attn_unrot(G float *out, G u8 *oq, const G float *gate, u32 hd, u32 nh, u32 gstride, u32 os, u32 oqs, u32 gs) {
  out = TOK(out, os), oq = oq ? TOK(oq, oqs) : oq;
  if (gate) gate = TOKC(gate, gs);
  const u32 h = wgid(), t = tid();
  float o = wht_wg(t < hd ? out[h * hd + t] : 0.0f, t, hd, qk_buf);
  if (gate && t < hd) o = o * sigmoidf(gate[h * gstride + t]);
  if (t < hd) out[h * hd + t] = o;
  if (oq && t < hd) quant_wave(o, (h * hd + t) >> 5, oq, nh * hd / 32u);
}

/* Linear attention (Gated DeltaNet) of T <= 16 tokens at positions pos ..
 * pos + T - 1, one after the other; one workgroup per value head h (key
 * head kh = h % nk), state dims 128 x 128. Token t: in + t * is = [q k v (cd)
 * | z (inner) | beta (nv) | alpha (nv)], inner = nv * 128; output at out +
 * t * os, its Q8 copy at oq + t * qs. ring: the conv inputs of the last 32
 * positions [slot][cd] (slot = position % 32). S: ns (4 or 8) state slots [slot][h][i][j]
 * (i: key dim, j: value dim); the state is read from slot c and the state
 * after token t is written to slot (c + t) % ns (only for t >= wfrom: a prompt chunk keeps only its last state), so that a speculative step
 * can go back to the state after any of its tokens. Each thread reads and
 * writes only its own state values, so slot c can be overwritten. Thread t:
 * value dim j = t % 128, key dims i of half t / 128. The CPU backend (cpu.c,
 * gdn) does the same arithmetic for one token (slot c = 0).
 * rec (or NULL): instead of a state per token, the verify run keeps one slot
 * (the state after token 0 is written to it) and, for each token t >= 1 and
 * each head, a record of what the state update used: rec + ((t - 1) * nv + h)
 * * GDN_RECF floats = [decay, 3 unused | k (128) | delta (128)]. ie_gdn_replay
 * applies the records of the accepted tokens to the slot afterwards. */
#define GDN_RING 32u
#define GDN_RECF 260u
#define GDN_RECK 4u
#define GDN_RECD 132u
static LDS float gd_q[128], gd_k[128], gd_r[8];
/* conv input of channel c at token u of this launch, or (before the launch)
 * from the ring; 0 before position 0 */
static inline float conv_in(const G float *in, u32 is, const G float *ring, u32 c, u32 t, u32 d, u32 pos, u32 cd) {
  if (d <= t) return in[(t - d) * is + c];
  const u32 p = pos + t;
  return p >= d ? ring[((p - d) & (GDN_RING - 1u)) * cd + c] : 0.0f;
}
/* the same for node t of a tree verify: the input d levels up its path (d <= its depth) or, before the root, the
 * ring at the position d before it */
static inline float conv_in_tr(const G float *in, u32 is, const G float *ring, u32 c, u32 t, u32 d, u32 pos, u32 cd,
                               const G u8 *tr) {
  if (d == 0u) return in[t * is + c];
  const u32 a = tr[TR_A1 + 16u * (d - 1u) + t];
  if (a != 0xFFu) return in[a * is + c];
  const u32 p = pos + tr[TR_DEP + t];
  return p >= d ? ring[((p - d) & (GDN_RING - 1u)) * cd + c] : 0.0f;
}
static inline float conv_ch_tr(const G float *in, u32 is, const G float *ring, const G float *cw, u32 c, u32 t, u32 pos,
                               u32 cd, const G u8 *tr) {
  float acc = 0.0f;
  for (u32 j = 0; j < 4u; j++) acc += conv_in_tr(in, is, ring, c, t, 3u - j, pos, cd, tr) * cw[c * 4u + j];
  return acc / (1.0f + __builtin_expf(-acc));
}
static inline float conv_ch(const G float *in, u32 is, G float *ring, const G float *cw, u32 c, u32 t, u32 pos, u32 cd,
                            int writer) { /* writer = 0: the host stores the ring after the launch (ie_ring_store) */
  float acc = 0.0f;
  for (u32 j = 0; j < 4u; j++) /* oldest first, as ggml_ssm_conv */
    acc += conv_in(in, is, ring, c, t, 3u - j, pos, cd) * cw[c * 4u + j];
  /* slot (pos + t) % GDN_RING: no workgroup reads it in this launch (reads
   * of the ring are of positions pos - 3 .. pos - 1, writes of pos .. pos +
   * 15: 19 slots < GDN_RING) */
  if (writer) ring[((pos + t) & (GDN_RING - 1u)) * cd + c] = in[t * is + c];
  return acc / (1.0f + __builtin_expf(-acc));
}
/* Linear attention for 1 .. 4 tokens (decode, speculative verify): one
 * workgroup per value head, the gated RMSNorm and the Q8 copy fused (no
 * second launch). Thread t: value dim j = t % 128, key dims i of half t /
 * 128. Same state slots and ring as ie_gdn. */
static LDS float gd1_v[128], gd1_p[2][128];
/* GDN_WRSPLIT (default 1): the state sweep that may store the state is compiled twice, with the store and without.
 * With `if (wr)` inside the unrolled sweep every element got its own branch, and no LDS load could move above one:
 * each of the 64 k (and q) loads waited alone (~5 us per token at Saluki's shapes). */
#ifndef GDN_WRSPLIT
#define GDN_WRSPLIT 1
#endif
#define GDN_SWEEP_UPD(K, Q, WR)                                                                                               \
  for (u32 ii = 0; ii < 64u; ii++) {                                                                                      \
    st[ii] += K[half * 64u + ii] * delta;                                                                                 \
    if (WR) Sw[ii * 128u] = st[ii];                                                                                       \
    po += st[ii] * Q[half * 64u + ii];                                                                                    \
  }
/* Inside the token loop the threads share only LDS, so its barriers are LDS barriers (lbarrier: no wait for the
 * global stores of the records and outputs). */
/* Specialized T=1 decode ie_gdn1 with nontemporal state S loads/stores (avoids MALL eviction
 * of ie_pf_run's prefetched weights; bitwise identical to ie_gdn1 for T=1, rec=NULL). */
KERNEL ie_gdn1_t1(const G float *in, G float *out, G u8 *oq, G float *ring, G float *S, const G float *cw, const G float *dtb,
                  const G float *sa, const G float *nw, u32 pos, u32 cd, u32 nk, u32 nv, float eps, u32 is, u32 os,
                  u32 qs, u32 c, u32 rw) {
  const u32 h = wgid(), t0 = tid(), j = t0 & 127u, half = t0 >> 7, kh = h % nk, w = t0 >> 5, inner = nv * 128u;
  const unsigned long slot = (unsigned long)nv * 16384u, own = (unsigned long)h * 16384u + half * 64u * 128u + j;
  const u32 ca = half ? nk * 128u + kh * 128u + j : kh * 128u + j, cv = 2u * nk * 128u + h * 128u + j;
  G float *Sp = S + c * slot + own;
  float st[64];
  if (pos) {
    for (u32 ii = 0; ii < 64u; ii++) st[ii] = __builtin_nontemporal_load(&Sp[ii * 128u]);
  } else {
    for (u32 ii = 0; ii < 64u; ii++) st[ii] = 0.0f;
  }
  const float dth = dtb[h], sah = sa[h], nwj = nw[j];
  const int sig_z = eps < 0.0f;
  const float aeps = sig_z ? -eps : eps;
  const float a = conv_ch(in, is, ring, cw, ca, 0u, pos, cd, rw && h == kh);
  const float vv = half ? 0.0f : conv_ch(in, is, ring, cw, cv, 0u, pos, cd, rw);
  const float ss = wave_sum_all(a * a);
  if (lane() == 0u) gd_r[w] = ss;
  lbarrier();
  const float n2 = half ? gd_r[4] + gd_r[5] + gd_r[6] + gd_r[7] : gd_r[0] + gd_r[1] + gd_r[2] + gd_r[3];
  const float an = a * (1.0f / __builtin_sqrtf(n2 + aeps));
  if (half) gd_k[j] = an;
  else gd_q[j] = an, gd1_v[j] = vv;
  const float beta = sigmoidf(in[cd + inner + h]);
  const float al = in[cd + inner + nv + h] + dth;
  const float sp = al > 20.0f ? al : __builtin_logf(1.0f + __builtin_expf(al));
  const float decay = __builtin_expf(sp * sah);
  lbarrier();
  float pk = 0.0f;
  for (u32 ii = 0; ii < 64u; ii++) {
    st[ii] = st[ii] * decay;
    pk += st[ii] * gd_k[half * 64u + ii];
  }
  gd1_p[half][j] = pk;
  lbarrier();
  const float delta = (gd1_v[j] - (gd1_p[0][j] + gd1_p[1][j])) * beta;
  lbarrier();
  float po = 0.0f;
  for (u32 ii = 0; ii < 64u; ii++) {
    st[ii] += gd_k[half * 64u + ii] * delta;
    __builtin_nontemporal_store(st[ii], &Sp[ii * 128u]);
    po += st[ii] * gd_q[half * 64u + ii];
  }
  gd1_p[half][j] = po;
  lbarrier();
  const float o = (gd1_p[0][j] + gd1_p[1][j]) * (1.0f / __builtin_sqrtf(128.0f));
  const float s2 = wave_sum_all(o * o);
  if (lane() == 0u) gd_r[w] = s2;
  lbarrier();
  if (!half) {
    const float n3 = gd_r[0] + gd_r[1] + gd_r[2] + gd_r[3];
    const float z = in[cd + h * 128u + j];
    const float zg = sig_z ? (1.0f / (1.0f + __builtin_expf(-z))) : (z / (1.0f + __builtin_expf(-z)));
    const float y = o * (1.0f / __builtin_sqrtf(n3 / 128.0f + aeps)) * nwj * zg;
    if (out) out[h * 128u + j] = y;
    if (oq) quant_wave(y, (h * 128u + j) >> 5, oq, inner >> 5);
  }
}
typedef float gdn_f4 __attribute__((ext_vector_type(4)));
static LDS gdn_f4 gd1_p4[8][32], gd2_p4[8][32];
static LDS float gd_k6[128] __attribute__((aligned(16))), gd_q6[128] __attribute__((aligned(16))),
    gd_v6[128] __attribute__((aligned(16)));
static inline __attribute__((always_inline)) void gdn1_t1_v4_body(
    const G float *in, G float *out, G u8 *oq, G float *ring, G float *S, const G float *cw, const G float *dtb,
    const G float *sa, const G float *nw, u32 pos, u32 cd, u32 nk, u32 nv, float eps, u32 is, u32 os,
    u32 qs, u32 c, u32 rw, int nt_store, int dbl_buf) {
  const u32 h = wgid(), t0 = tid(), j = t0 & 127u, half = t0 >> 7, kh = h % nk, w = t0 >> 5, inner = nv * 128u;
  const u32 jc4 = t0 & 31u, jc = jc4 * 4u, rbase = w * 16u;
  const unsigned long slot = (unsigned long)nv * 16384u;
  const u32 ca = half ? nk * 128u + kh * 128u + j : kh * 128u + j, cv = 2u * nk * 128u + h * 128u + j;
  G gdn_f4 *Sp4 = (G gdn_f4 *)(S + c * slot + (unsigned long)h * 16384u + rbase * 128u + jc);
  gdn_f4 st[16];
  if (pos) {
#pragma unroll
    for (u32 rr = 0; rr < 16u; rr++) st[rr] = __builtin_nontemporal_load(&Sp4[rr * 32u]);
  } else {
#pragma unroll
    for (u32 rr = 0; rr < 16u; rr++) st[rr] = (gdn_f4)(0.0f);
  }
  const float dth = dtb[h], sah = sa[h], nwj = nw[j];
  const int sig_z = eps < 0.0f;
  const float aeps = sig_z ? -eps : eps;
  const float a = conv_ch(in, is, ring, cw, ca, 0u, pos, cd, rw && h == kh);
  const float vv = half ? 0.0f : conv_ch(in, is, ring, cw, cv, 0u, pos, cd, rw);
  const float ss = wave_sum_all(a * a);
  if (lane() == 0u) gd_r[w] = ss;
  lbarrier();
  const float n2 = half ? gd_r[4] + gd_r[5] + gd_r[6] + gd_r[7] : gd_r[0] + gd_r[1] + gd_r[2] + gd_r[3];
  const float an = a * (1.0f / __builtin_sqrtf(n2 + aeps));
  if (half) gd_k[j] = an;
  else gd_q[j] = an, gd1_v[j] = vv;
  const float beta = sigmoidf(in[cd + inner + h]);
  const float al = in[cd + inner + nv + h] + dth;
  const float sp = al > 20.0f ? al : __builtin_logf(1.0f + __builtin_expf(al));
  const float decay = __builtin_expf(sp * sah);
  lbarrier();
  gdn_f4 pk = (gdn_f4)(0.0f);
#pragma unroll
  for (u32 rr = 0; rr < 16u; rr++) {
    st[rr] = st[rr] * decay;
    pk += st[rr] * gd_k[rbase + rr];
  }
  gd1_p4[w][jc4] = pk;
  lbarrier();
  const gdn_f4 pk0 = (gd1_p4[0][jc4] + gd1_p4[1][jc4]) + (gd1_p4[2][jc4] + gd1_p4[3][jc4]);
  const gdn_f4 pk1 = (gd1_p4[4][jc4] + gd1_p4[5][jc4]) + (gd1_p4[6][jc4] + gd1_p4[7][jc4]);
  const gdn_f4 vv4 = (gdn_f4){gd1_v[jc], gd1_v[jc + 1u], gd1_v[jc + 2u], gd1_v[jc + 3u]};
  const gdn_f4 delta4 = (vv4 - (pk0 + pk1)) * beta;
  if (!dbl_buf) lbarrier();
  gdn_f4 po = (gdn_f4)(0.0f);
#pragma unroll
  for (u32 rr = 0; rr < 16u; rr++) {
    st[rr] += gd_k[rbase + rr] * delta4;
    if (nt_store) __builtin_nontemporal_store(st[rr], &Sp4[rr * 32u]);
    else Sp4[rr * 32u] = st[rr];
    po += st[rr] * gd_q[rbase + rr];
  }
  if (dbl_buf) gd2_p4[w][jc4] = po;
  else gd1_p4[w][jc4] = po;
  lbarrier();
  const u32 j4 = j >> 2, jl = j & 3u;
  float o0, o1;
  if (dbl_buf) {
    o0 = (gd2_p4[0][j4][jl] + gd2_p4[1][j4][jl]) + (gd2_p4[2][j4][jl] + gd2_p4[3][j4][jl]);
    o1 = (gd2_p4[4][j4][jl] + gd2_p4[5][j4][jl]) + (gd2_p4[6][j4][jl] + gd2_p4[7][j4][jl]);
  } else {
    o0 = (gd1_p4[0][j4][jl] + gd1_p4[1][j4][jl]) + (gd1_p4[2][j4][jl] + gd1_p4[3][j4][jl]);
    o1 = (gd1_p4[4][j4][jl] + gd1_p4[5][j4][jl]) + (gd1_p4[6][j4][jl] + gd1_p4[7][j4][jl]);
  }
  const float o = (o0 + o1) * (1.0f / __builtin_sqrtf(128.0f));
  const float s2 = wave_sum_all(o * o);
  if (lane() == 0u) gd_r[w] = s2;
  lbarrier();
  if (!half) {
    const float n3 = gd_r[0] + gd_r[1] + gd_r[2] + gd_r[3];
    const float z = in[cd + h * 128u + j];
    const float zg = sig_z ? (1.0f / (1.0f + __builtin_expf(-z))) : (z / (1.0f + __builtin_expf(-z)));
    const float y = o * (1.0f / __builtin_sqrtf(n3 / 128.0f + aeps)) * nwj * zg;
    if (out) out[h * 128u + j] = y;
    if (oq) quant_wave(y, (h * 128u + j) >> 5, oq, inner >> 5);
  }
}
KERNEL ie_gdn1_t1_v4(const G float *in, G float *out, G u8 *oq, G float *ring, G float *S, const G float *cw, const G float *dtb,
                     const G float *sa, const G float *nw, u32 pos, u32 cd, u32 nk, u32 nv, float eps, u32 is, u32 os,
                     u32 qs, u32 c, u32 rw) {
  gdn1_t1_v4_body(in, out, oq, ring, S, cw, dtb, sa, nw, pos, cd, nk, nv, eps, is, os, qs, c, rw, 0, 0);
}
KERNEL ie_gdn1_t1_v4_nt(const G float *in, G float *out, G u8 *oq, G float *ring, G float *S, const G float *cw, const G float *dtb,
                        const G float *sa, const G float *nw, u32 pos, u32 cd, u32 nk, u32 nv, float eps, u32 is, u32 os,
                        u32 qs, u32 c, u32 rw) {
  gdn1_t1_v4_body(in, out, oq, ring, S, cw, dtb, sa, nw, pos, cd, nk, nv, eps, is, os, qs, c, rw, 1, 0);
}
/* Same as _v4_nt, but the final po reduction lands in a second LDS buffer (gd2_p4), so the
 * read/write hazard on gd1_p4's column jc no longer needs the barrier before the update sweep. */
KERNEL ie_gdn1_t1_v5_nt(const G float *in, G float *out, G u8 *oq, G float *ring, G float *S, const G float *cw, const G float *dtb,
                        const G float *sa, const G float *nw, u32 pos, u32 cd, u32 nk, u32 nv, float eps, u32 is, u32 os,
                        u32 qs, u32 c, u32 rw) {
  gdn1_t1_v4_body(in, out, oq, ring, S, cw, dtb, sa, nw, pos, cd, nk, nv, eps, is, os, qs, c, rw, 1, 1);
}
/* Same as _v5_nt, but gd_k/gd_q/gd1_v live in 16-byte-aligned arrays and are read back as
 * 128-bit LDS vectors (4 ds_read_b128 per sweep instead of 16 ds_read_b32). */
static inline __attribute__((always_inline)) void gdn1_t1_v6_body(
    const G float *in, G float *out, G u8 *oq, G float *ring, G float *S, const G float *cw, const G float *dtb,
    const G float *sa, const G float *nw, u32 pos, u32 cd, u32 nk, u32 nv, float eps, u32 is, u32 os, u32 qs, u32 c,
    u32 rw) {
  const u32 h = wgid(), t0 = tid(), j = t0 & 127u, half = t0 >> 7, kh = h % nk, w = t0 >> 5, inner = nv * 128u;
  const u32 jc4 = t0 & 31u, jc = jc4 * 4u, rbase = w * 16u;
  const unsigned long slot = (unsigned long)nv * 16384u;
  const u32 ca = half ? nk * 128u + kh * 128u + j : kh * 128u + j, cv = 2u * nk * 128u + h * 128u + j;
  G gdn_f4 *Sp4 = (G gdn_f4 *)(S + c * slot + (unsigned long)h * 16384u + rbase * 128u + jc);
  gdn_f4 st[16];
  if (pos) {
#pragma unroll
    for (u32 rr = 0; rr < 16u; rr++) st[rr] = __builtin_nontemporal_load(&Sp4[rr * 32u]);
  } else {
#pragma unroll
    for (u32 rr = 0; rr < 16u; rr++) st[rr] = (gdn_f4)(0.0f);
  }
  const float dth = dtb[h], sah = sa[h];
  const int sig_z = eps < 0.0f;
  const float aeps = sig_z ? -eps : eps;
  const float a = conv_ch(in, is, ring, cw, ca, 0u, pos, cd, rw && h == kh);
  const float vv = half ? 0.0f : conv_ch(in, is, ring, cw, cv, 0u, pos, cd, rw);
  const float ss = wave_sum_all(a * a);
  if (lane() == 0u) gd_r[w] = ss;
  lbarrier();
  const float n2 = half ? gd_r[4] + gd_r[5] + gd_r[6] + gd_r[7] : gd_r[0] + gd_r[1] + gd_r[2] + gd_r[3];
  const float an = a * (1.0f / __builtin_sqrtf(n2 + aeps));
  if (half) gd_k6[j] = an;
  else gd_q6[j] = an, gd_v6[j] = vv;
  const float beta = sigmoidf(in[cd + inner + h]);
  const float al = in[cd + inner + nv + h] + dth;
  const float sp = al > 20.0f ? al : __builtin_logf(1.0f + __builtin_expf(al));
  const float decay = __builtin_expf(sp * sah);
  lbarrier();
  gdn_f4 pk = (gdn_f4)(0.0f);
#pragma unroll
  for (u32 c4 = 0; c4 < 4u; c4++) {
    const gdn_f4 kk = *(const LDSP gdn_f4 *)(gd_k6 + rbase + 4u * c4);
#pragma unroll
    for (u32 q = 0; q < 4u; q++) {
      const u32 rr = c4 * 4u + q;
      st[rr] = st[rr] * decay;
      pk += st[rr] * kk[q];
    }
  }
  gd1_p4[w][jc4] = pk;
  lbarrier();
  const gdn_f4 pk0 = (gd1_p4[0][jc4] + gd1_p4[1][jc4]) + (gd1_p4[2][jc4] + gd1_p4[3][jc4]);
  const gdn_f4 pk1 = (gd1_p4[4][jc4] + gd1_p4[5][jc4]) + (gd1_p4[6][jc4] + gd1_p4[7][jc4]);
  const gdn_f4 vv4 = *(const LDSP gdn_f4 *)(gd_v6 + jc);
  const gdn_f4 delta4 = (vv4 - (pk0 + pk1)) * beta;
  gdn_f4 po = (gdn_f4)(0.0f);
#pragma unroll
  for (u32 c4 = 0; c4 < 4u; c4++) {
    const gdn_f4 kk = *(const LDSP gdn_f4 *)(gd_k6 + rbase + 4u * c4);
    const gdn_f4 qq = *(const LDSP gdn_f4 *)(gd_q6 + rbase + 4u * c4);
#pragma unroll
    for (u32 q = 0; q < 4u; q++) {
      const u32 rr = c4 * 4u + q;
      st[rr] += kk[q] * delta4;
      __builtin_nontemporal_store(st[rr], &Sp4[rr * 32u]);
      po += st[rr] * qq[q];
    }
  }
  gd2_p4[w][jc4] = po;
  lbarrier();
  const u32 j4 = j >> 2, jl = j & 3u;
  const float o0 = (gd2_p4[0][j4][jl] + gd2_p4[1][j4][jl]) + (gd2_p4[2][j4][jl] + gd2_p4[3][j4][jl]);
  const float o1 = (gd2_p4[4][j4][jl] + gd2_p4[5][j4][jl]) + (gd2_p4[6][j4][jl] + gd2_p4[7][j4][jl]);
  const float nwj = nw[j];
  const float o = (o0 + o1) * (1.0f / __builtin_sqrtf(128.0f));
  const float s2 = wave_sum_all(o * o);
  if (lane() == 0u) gd_r[w] = s2;
  lbarrier();
  if (!half) {
    const float n3 = gd_r[0] + gd_r[1] + gd_r[2] + gd_r[3];
    const float z = in[cd + h * 128u + j];
    const float zg = sig_z ? (1.0f / (1.0f + __builtin_expf(-z))) : (z / (1.0f + __builtin_expf(-z)));
    const float y = o * (1.0f / __builtin_sqrtf(n3 / 128.0f + aeps)) * nwj * zg;
    if (out) out[h * 128u + j] = y;
    if (oq) quant_wave(y, (h * 128u + j) >> 5, oq, inner >> 5);
  }
}
KERNEL ie_gdn1_t1_v6_nt(const G float *in, G float *out, G u8 *oq, G float *ring, G float *S, const G float *cw, const G float *dtb,
                        const G float *sa, const G float *nw, u32 pos, u32 cd, u32 nk, u32 nv, float eps, u32 is, u32 os,
                        u32 qs, u32 c, u32 rw) {
  gdn1_t1_v6_body(in, out, oq, ring, S, cw, dtb, sa, nw, pos, cd, nk, nv, eps, is, os, qs, c, rw);
}
/* DAMP FP16 recurrent state T=1 GDN1 (v6 structure, 80 VGPR / 16 waves / 0 spills):
 * keeps state in f16 registers (32 VGPRs vs 64), 64-bit f16x4 NT loads/stores (halving state
 * DRAM traffic 126 -> 63 MB/tok), full FP32 internal delta-rule math, single f16 rounding/tok. */
typedef f16 gdn_h4 __attribute__((ext_vector_type(4)));
typedef float gdn_f2 __attribute__((ext_vector_type(2)));
typedef f16 gdn_h2 __attribute__((ext_vector_type(2)));
static inline gdn_f4 gdn_cvt4(gdn_h4 hv) { return (gdn_f4){(float)hv[0], (float)hv[1], (float)hv[2], (float)hv[3]}; }
static inline gdn_h4 gdn_rnd4(gdn_f4 nv) {
  const gdn_h2 lo = __builtin_convertvector((gdn_f2){nv[0], nv[1]}, gdn_h2);
  const gdn_h2 hi = __builtin_convertvector((gdn_f2){nv[2], nv[3]}, gdn_h2);
  return (gdn_h4){lo[0], lo[1], hi[0], hi[1]};
}
static inline __attribute__((always_inline)) void gdn1_t1_v6_f16r_body(
    const G float *in, G float *out, G u8 *oq, G float *ring, G float *S, const G float *cw, const G float *dtb,
    const G float *sa, const G float *nw, u32 pos, u32 cd, u32 nk, u32 nv, float eps, u32 is, u32 os, u32 qs, u32 c,
    u32 rw, const int nt) {
  const u32 h = wgid(), t0 = tid(), j = t0 & 127u, half = t0 >> 7, kh = h % nk, w = t0 >> 5, inner = nv * 128u;
  const u32 jc4 = t0 & 31u, jc = jc4 * 4u, rbase = w * 16u;
  const unsigned long slot = (unsigned long)nv * 16384u;
  const u32 ca = half ? nk * 128u + kh * 128u + j : kh * 128u + j, cv = 2u * nk * 128u + h * 128u + j;
  G gdn_h4 *Sph4 = (G gdn_h4 *)((G f16 *)S + c * slot + (unsigned long)h * 16384u + (unsigned long)rbase * 128u + jc);
  gdn_h4 sth[16];
  if (pos) {
#pragma unroll
    for (u32 rr = 0; rr < 16u; rr++) sth[rr] = nt ? __builtin_nontemporal_load(&Sph4[rr * 32u]) : Sph4[rr * 32u];
  } else {
#pragma unroll
    for (u32 rr = 0; rr < 16u; rr++) sth[rr] = (gdn_h4){0.0f, 0.0f, 0.0f, 0.0f};
  }
  const float dth = dtb[h], sah = sa[h];
  const int sig_z = eps < 0.0f;
  const float aeps = sig_z ? -eps : eps;
  const float a = conv_ch(in, is, ring, cw, ca, 0u, pos, cd, rw && h == kh);
  const float vv = half ? 0.0f : conv_ch(in, is, ring, cw, cv, 0u, pos, cd, rw);
  const float ss = wave_sum_all(a * a);
  if (lane() == 0u) gd_r[w] = ss;
  lbarrier();
  const float n2 = half ? gd_r[4] + gd_r[5] + gd_r[6] + gd_r[7] : gd_r[0] + gd_r[1] + gd_r[2] + gd_r[3];
  const float an = a * (1.0f / __builtin_sqrtf(n2 + aeps));
  if (half) gd_k6[j] = an;
  else gd_q6[j] = an, gd_v6[j] = vv;
  const float beta = sigmoidf(in[cd + inner + h]);
  const float al = in[cd + inner + nv + h] + dth;
  const float sp = al > 20.0f ? al : __builtin_logf(1.0f + __builtin_expf(al));
  const float decay = __builtin_expf(sp * sah);
  lbarrier();
  gdn_f4 pk = (gdn_f4)(0.0f);
#pragma unroll
  for (u32 c4 = 0; c4 < 4u; c4++) {
    const gdn_f4 kk = *(const LDSP gdn_f4 *)(gd_k6 + rbase + 4u * c4);
#pragma unroll
    for (u32 q = 0; q < 4u; q++) pk += gdn_cvt4(sth[c4 * 4u + q]) * kk[q];
  }
  gd1_p4[w][jc4] = pk * decay;
  lbarrier();
  const gdn_f4 pk0 = (gd1_p4[0][jc4] + gd1_p4[1][jc4]) + (gd1_p4[2][jc4] + gd1_p4[3][jc4]);
  const gdn_f4 pk1 = (gd1_p4[4][jc4] + gd1_p4[5][jc4]) + (gd1_p4[6][jc4] + gd1_p4[7][jc4]);
  const gdn_f4 vv4 = *(const LDSP gdn_f4 *)(gd_v6 + jc);
  const gdn_f4 delta4 = (vv4 - (pk0 + pk1)) * beta;
  gdn_f4 po = (gdn_f4)(0.0f);
#pragma unroll
  for (u32 c4 = 0; c4 < 4u; c4++) {
    const gdn_f4 kk = *(const LDSP gdn_f4 *)(gd_k6 + rbase + 4u * c4);
    const gdn_f4 qq = *(const LDSP gdn_f4 *)(gd_q6 + rbase + 4u * c4);
#pragma unroll
    for (u32 q = 0; q < 4u; q++) {
      const u32 rr = c4 * 4u + q;
      const gdn_f4 nv = gdn_cvt4(sth[rr]) * decay + delta4 * kk[q];
      sth[rr] = gdn_rnd4(nv);
      if (nt) __builtin_nontemporal_store(sth[rr], &Sph4[rr * 32u]);
      else Sph4[rr * 32u] = sth[rr];
      po += nv * qq[q];
    }
  }
  gd2_p4[w][jc4] = po;
  lbarrier();
  const u32 j4 = j >> 2, jl = j & 3u;
  const float o0 = (gd2_p4[0][j4][jl] + gd2_p4[1][j4][jl]) + (gd2_p4[2][j4][jl] + gd2_p4[3][j4][jl]);
  const float o1 = (gd2_p4[4][j4][jl] + gd2_p4[5][j4][jl]) + (gd2_p4[6][j4][jl] + gd2_p4[7][j4][jl]);
  const float nwj = nw[j];
  const float o = (o0 + o1) * (1.0f / __builtin_sqrtf(128.0f));
  const float s2 = wave_sum_all(o * o);
  if (lane() == 0u) gd_r[w] = s2;
  lbarrier();
  if (!half) {
    const float n3 = gd_r[0] + gd_r[1] + gd_r[2] + gd_r[3];
    const float z = in[cd + h * 128u + j];
    const float zg = sig_z ? (1.0f / (1.0f + __builtin_expf(-z))) : (z / (1.0f + __builtin_expf(-z)));
    const float y = o * (1.0f / __builtin_sqrtf(n3 / 128.0f + aeps)) * nwj * zg;
    if (out) out[h * 128u + j] = y;
    if (oq) quant_wave(y, (h * 128u + j) >> 5, oq, inner >> 5);
  }
}
KERNEL ie_gdn1_t1_v6_f16r(const G float *in, G float *out, G u8 *oq, G float *ring, G float *S, const G float *cw, const G float *dtb,
                          const G float *sa, const G float *nw, u32 pos, u32 cd, u32 nk, u32 nv, float eps, u32 is, u32 os,
                          u32 qs, u32 c, u32 rw) {
  gdn1_t1_v6_f16r_body(in, out, oq, ring, S, cw, dtb, sa, nw, pos, cd, nk, nv, eps, is, os, qs, c, rw, 1);
}
KERNEL ie_gdn1_t1_v6_f16r_t(const G float *in, G float *out, G u8 *oq, G float *ring, G float *S, const G float *cw, const G float *dtb,
                            const G float *sa, const G float *nw, u32 pos, u32 cd, u32 nk, u32 nv, float eps, u32 is, u32 os,
                            u32 qs, u32 c, u32 rw) {
  gdn1_t1_v6_f16r_body(in, out, oq, ring, S, cw, dtb, sa, nw, pos, cd, nk, nv, eps, is, os, qs, c, rw, 0);
}
KERNEL ie_gdn1(const G float *in, G float *out, G u8 *oq, G float *ring, G float *S, const G float *cw, const G float *dtb,
               const G float *sa, const G float *nw, u32 pos, u32 cd, u32 nk, u32 nv, float eps, u32 T, u32 is, u32 os,
               u32 qs, u32 c, u32 wfrom, u32 rw, u32 ns, G float *rec) {
  const u32 h = wgid(), t0 = tid(), j = t0 & 127u, half = t0 >> 7, kh = h % nk, w = t0 >> 5, inner = nv * 128u;
  const unsigned long slot = (unsigned long)nv * 16384u, own = (unsigned long)h * 16384u + half * 64u * 128u + j;
  const u32 ca = half ? nk * 128u + kh * 128u + j : kh * 128u + j, cv = 2u * nk * 128u + h * 128u + j;
  float st[64];
  for (u32 ii = 0; ii < 64u; ii++) st[ii] = pos ? S[c * slot + own + ii * 128u] : 0.0f;
  const float dth = dtb[h], sah = sa[h], nwj = nw[j];
  const int sig_z = eps < 0.0f;
  const float aeps = sig_z ? -eps : eps;
  for (u32 t = 0; t < T; t++) {
    const G float *it = in + t * is;
    const float a = conv_ch(in, is, ring, cw, ca, t, pos, cd, rw && h == kh);
    const float vv = half ? 0.0f : conv_ch(in, is, ring, cw, cv, t, pos, cd, rw);
    const float ss = wave_sum_all(a * a);
    if (lane() == 0u) gd_r[w] = ss;
    lbarrier();
    const float n2 = half ? gd_r[4] + gd_r[5] + gd_r[6] + gd_r[7] : gd_r[0] + gd_r[1] + gd_r[2] + gd_r[3];
    const float an = a * (1.0f / __builtin_sqrtf(n2 + aeps));
    G float *rt = rec && t ? rec + ((unsigned long)(t - 1u) * nv + h) * GDN_RECF : (G float *)0; /* this token's record */
    if (half) {
      gd_k[j] = an;
      if (rt) rt[GDN_RECK + j] = an;
    } else gd_q[j] = an, gd1_v[j] = vv;
    const float beta = sigmoidf(it[cd + inner + h]);
    const float al = it[cd + inner + nv + h] + dth;
    const float sp = al > 20.0f ? al : __builtin_logf(1.0f + __builtin_expf(al));
    const float decay = __builtin_expf(sp * sah);
    if (rt && t0 == 0u) rt[0] = decay;
    lbarrier();
    float pk = 0.0f;
    for (u32 ii = 0; ii < 64u; ii++) {
      st[ii] = st[ii] * decay;
      pk += st[ii] * gd_k[half * 64u + ii];
    }
    gd1_p[half][j] = pk;
    lbarrier();
    const float delta = (gd1_v[j] - (gd1_p[0][j] + gd1_p[1][j])) * beta;
    if (rt && !half) rt[GDN_RECD + j] = delta;
    lbarrier();
    float po = 0.0f;
    G float *Sw = S + ((c + t) % ns) * slot + own;
    const int wr = t >= wfrom && (!rec || t == 0u); /* uniform; with records only token 0's state is kept */
    if (GDN_WRSPLIT && wr) GDN_SWEEP_UPD(gd_k, gd_q, 1) else GDN_SWEEP_UPD(gd_k, gd_q, GDN_WRSPLIT ? 0 : wr)
    gd1_p[half][j] = po;
    lbarrier();
    const float o = (gd1_p[0][j] + gd1_p[1][j]) * (1.0f / __builtin_sqrtf(128.0f));
    const float s2 = wave_sum_all(o * o);
    if (lane() == 0u) gd_r[w] = s2;
    lbarrier();
    if (!half) { /* whole waves */
      const float n3 = gd_r[0] + gd_r[1] + gd_r[2] + gd_r[3];
      const float z = it[cd + h * 128u + j];
      const float zg = sig_z ? (1.0f / (1.0f + __builtin_expf(-z))) : (z / (1.0f + __builtin_expf(-z)));
      const float y = o * (1.0f / __builtin_sqrtf(n3 / 128.0f + aeps)) * nwj * zg;
#ifdef IE_MEGA
      out[t * os + h * 128u + j] = y;
#else
      if (out) out[t * os + h * 128u + j] = y;
#endif
      if (oq) quant_wave(y, (h * 128u + j) >> 5, oq + t * qs, inner >> 5);
    }
    lbarrier();
  }
}

#ifndef IE_MEGA
/* ie_gdn1 for 2 .. 16 tokens with the state-free work of all tokens done ahead of the state loop: the conv, the L2
 * norms of q and k, beta and the decay of every token are computed together (their loads in flight at once, the
 * ring stores after them) and kept in LDS, so the loop over the tokens holds only the two state sweeps and 2
 * barriers (ie_gdn1: global load waits and 5 barriers per token); the gated norm and the Q8 copy of all tokens run
 * after the loop, a token per wave. Same arguments, thread mapping, records and arithmetic as ie_gdn1 (each value
 * is computed by the same operations in the same order, the norm sums over the same 4 wave sums). */
/* tr (or NULL): a tree verify (TR_*; records mode): node t's conv inputs are its ancestors', and a node whose parent
 * is not node t - 1 starts from the state after the root (the slot) with the records of its parent's path applied
 * (as ie_gdn_replay: the state the parent had). The ring gets node t's inputs at position pos + t (src/hip.c moves
 * the accepted path's into place). */
#ifdef IE_SALUKI_GDN1P
#define GDN1P_KERNEL __attribute__((amdgpu_kernel, visibility("protected"))) void ie_saluki_gdn1p
#define IE_GDN1P_TCAP 8u
#else
#define GDN1P_KERNEL KERNEL ie_gdn1p
#define IE_GDN1P_TCAP 16u
#endif
static LDS float gp_q[IE_GDN1P_TCAP][128], gp_k[IE_GDN1P_TCAP][128], gp_v[IE_GDN1P_TCAP][128], gp_r[IE_GDN1P_TCAP][8],
    gp_bd[IE_GDN1P_TCAP][2], gp_px[2][128], gp_po[2][128], gp_d[IE_GDN1P_TCAP][128];
/* GDN1P_FUSE (default 1; not for a tree verify): one sweep over the state per token instead of two. Token t + 1's decay
 * and k sum need only the state after token t's update, so the sweep that updates the state for token t and sums its
 * output also applies token t + 1's decay and sums its k product: two independent chains per sweep and one barrier per
 * token (gp_px2 / gp_po2 alternate between tokens). Each value takes the same operations in the same order. */
#ifndef GDN1P_FUSE
#define GDN1P_FUSE 1
#endif
static LDS float gp_px2[2][2][128], gp_po2[2][2][128];
#include "ie_gdn_lazy.inc"
GDN1P_KERNEL(const G float *in, G float *out, G u8 *oq, G float *ring, G float *S, const G float *cw, const G float *dtb,
                const G float *sa, const G float *nw, u32 pos, u32 cd, u32 nk, u32 nv, float eps, u32 T, u32 is, u32 os,
                u32 qs, u32 c, u32 wfrom, u32 rw, u32 ns, G float *rec, const G u8 *tr,
                const G float *lazy_rec, u32 lazy_mask, unsigned long rls, u32 r_idx) {
#ifdef IE_SALUKI_GDN1P
  /* The host checks the eight-token linear Saluki records geometry. Keep
   * deferred replay and the token-zero store identical to the base path. */
  if (!rec) return;
  T = 8u;
  tr = (const G u8 *)0;
  nk = 16u;
  nv = 48u;
  cd = 10240u;
  c = wfrom = 0u;
  rw = ns = 1u;
#endif
  const u32 h = wgid(), t0 = tid(), j = t0 & 127u, half = t0 >> 7, kh = h % nk, w = t0 >> 5, inner = nv * 128u;
  const unsigned long slot = (unsigned long)nv * 16384u, own = (unsigned long)h * 16384u + half * 64u * 128u + j;
  const u32 ca = half ? nk * 128u + kh * 128u + j : kh * 128u + j, cv = 2u * nk * 128u + h * 128u + j;
  G float *S_slot_own = S + c * slot + own;
  float st[64];
  for (u32 ii = 0; ii < 64u; ii++) st[ii] = (pos || lazy_mask) ? S_slot_own[ii * 128u] : 0.0f;
  ie_gdn_lazy_apply(st, S_slot_own, lazy_rec, lazy_mask, rls, r_idx, nv, h, half, j, T > 0u && wfrom == 0u);
  /* conv + SiLU of every token; the sums of squares per wave */
#pragma unroll 4
  for (u32 t = 0; t < T; t++) {
    const float a = tr ? conv_ch_tr(in, is, ring, cw, ca, t, pos, cd, tr) : conv_ch(in, is, ring, cw, ca, t, pos, cd, 0);
    const float vv = half ? 0.0f : tr ? conv_ch_tr(in, is, ring, cw, cv, t, pos, cd, tr) : conv_ch(in, is, ring, cw, cv, t, pos, cd, 0);
    const float ss = wave_sum_all(a * a);
    if (lane() == 0u) gp_r[t][w] = ss;
    if (half) gp_k[t][j] = a; else gp_q[t][j] = a;
    if (!half) gp_v[t][j] = vv;
  }
  if (t0 < T) { /* thread t: beta and decay of token t */
    const G float *it = in + t0 * is;
    const float beta = sigmoidf(it[cd + inner + h]);
    const float al = it[cd + inner + nv + h] + dtb[h];
    const float sp = al > 20.0f ? al : __builtin_logf(1.0f + __builtin_expf(al));
    const float decay = __builtin_expf(sp * sa[h]);
    gp_bd[t0][0] = beta, gp_bd[t0][1] = decay;
    if (rec && t0) rec[((unsigned long)(t0 - 1u) * nv + h) * GDN_RECF] = decay;
  }
  if (rw) /* the conv inputs of this launch into the ring (slots no workgroup reads in this launch, as in ie_gdn1) */
    for (u32 t = 0; t < T; t++) {
      if (h == kh) ring[((pos + t) & (GDN_RING - 1u)) * cd + ca] = in[t * is + ca];
      if (!half) ring[((pos + t) & (GDN_RING - 1u)) * cd + cv] = in[t * is + cv];
    }
  lbarrier();
  const int sig_z = eps < 0.0f;
  const float aeps = sig_z ? -eps : eps;
  for (u32 t = 0; t < T; t++) { /* the L2 norm of q and k */
    const float n2 = half ? gp_r[t][4] + gp_r[t][5] + gp_r[t][6] + gp_r[t][7] : gp_r[t][0] + gp_r[t][1] + gp_r[t][2] + gp_r[t][3];
    const float an = (half ? gp_k[t][j] : gp_q[t][j]) * (1.0f / __builtin_sqrtf(n2 + aeps));
    if (half) {
      gp_k[t][j] = an;
      if (rec && t) rec[((unsigned long)(t - 1u) * nv + h) * GDN_RECF + GDN_RECK + j] = an;
    } else gp_q[t][j] = an;
  }
  lbarrier();
#if GDN1P_FUSE && !defined(IE_SALUKI_GDN1P)
  if (!tr) { /* see GDN1P_FUSE */
    float pk = 0.0f;
    {
      const float decay = gp_bd[0][1];
      for (u32 ii = 0; ii < 64u; ii++) {
        st[ii] = st[ii] * decay;
        pk += st[ii] * gp_k[0][half * 64u + ii];
      }
    }
    gp_px2[0][half][j] = pk;
    lbarrier();
    for (u32 t = 0; t < T; t++) {
      const u32 b = t & 1u;
      G float *rt = rec && t ? rec + ((unsigned long)(t - 1u) * nv + h) * GDN_RECF : (G float *)0; /* this token's record */
      const float delta = (gp_v[t][j] - (gp_px2[b][0][j] + gp_px2[b][1][j])) * gp_bd[t][0];
      if (rt && !half) rt[GDN_RECD + j] = delta;
      float po = 0.0f, pn = 0.0f;
      G float *Sw = S + ((c + t) % ns) * slot + own;
      const int wr = t >= wfrom && (!rec || t == 0u); /* uniform; with records only token 0's state is kept */
      if (t + 1u < T) { /* uniform */
        const float dn = gp_bd[t + 1u][1];
#define GDN1P_SWEEP2(WR)                                                                                                  \
  for (u32 ii = 0; ii < 64u; ii++) {                                                                                      \
    st[ii] += gp_k[t][half * 64u + ii] * delta;                                                                           \
    if (WR) Sw[ii * 128u] = st[ii];                                                                                       \
    po += st[ii] * gp_q[t][half * 64u + ii];                                                                              \
    st[ii] = st[ii] * dn;                                                                                                 \
    pn += st[ii] * gp_k[t + 1u][half * 64u + ii];                                                                         \
  }
        if (GDN_WRSPLIT && wr) GDN1P_SWEEP2(1) else GDN1P_SWEEP2(GDN_WRSPLIT ? 0 : wr)
#undef GDN1P_SWEEP2
        gp_px2[b ^ 1u][half][j] = pn;
      } else if (GDN_WRSPLIT && wr) GDN_SWEEP_UPD(gp_k[t], gp_q[t], 1) else GDN_SWEEP_UPD(gp_k[t], gp_q[t], GDN_WRSPLIT ? 0 : wr)
      gp_po2[b][half][j] = po;
      lbarrier();
      if (!half) gp_q[t][j] = (gp_po2[b][0][j] + gp_po2[b][1][j]) * (1.0f / __builtin_sqrtf(128.0f));
    }
  } else
#endif
  /* The records-only specialization uses these shorter state sweeps. On
   * gfx1201 they trade extra barriers for lower register pressure. */
  for (u32 t = 0; t < T; t++) {
    const float beta = gp_bd[t][0], decay = gp_bd[t][1];
    G float *rt = rec && t ? rec + ((unsigned long)(t - 1u) * nv + h) * GDN_RECF : (G float *)0; /* this token's record */
    if (tr && t && tr[TR_PAR + t] != t - 1u) { /* uniform: the state of the parent, from the root's */
      const u32 pa = tr[TR_PAR + t];
      for (u32 ii = 0; ii < 64u; ii++) st[ii] = S[c * slot + own + ii * 128u];
      for (u32 m = pa ? tr_anc(tr, pa) : 0u; m; m &= m - 1u) {
        const u32 u = (u32)__builtin_ctz(m);
        const float du = gp_bd[u][1], dl = gp_d[u][j];
        for (u32 ii = 0; ii < 64u; ii++) {
          st[ii] = st[ii] * du;
          st[ii] = __builtin_fmaf(gp_k[u][half * 64u + ii], dl, st[ii]);
        }
      }
    }
    float pk = 0.0f;
    for (u32 ii = 0; ii < 64u; ii++) {
      st[ii] = st[ii] * decay;
      pk += st[ii] * gp_k[t][half * 64u + ii];
    }
    gp_px[half][j] = pk;
    lbarrier();
    const float delta = (gp_v[t][j] - (gp_px[0][j] + gp_px[1][j])) * beta;
    if (rt && !half) rt[GDN_RECD + j] = delta;
    if (tr && !half) gp_d[t][j] = delta; /* the later nodes' replays */
    float po = 0.0f;
    G float *Sw = S + ((c + t) % ns) * slot + own;
    const int wr = t >= wfrom && (!rec || t == 0u); /* uniform; with records only token 0's state is kept */
    if (GDN_WRSPLIT && wr) GDN_SWEEP_UPD(gp_k[t], gp_q[t], 1) else GDN_SWEEP_UPD(gp_k[t], gp_q[t], GDN_WRSPLIT ? 0 : wr)
    gp_po[half][j] = po;
    lbarrier(); /* also: gp_px of this token is read before the next token writes it */
    if (!half) gp_q[t][j] = (gp_po[0][j] + gp_po[1][j]) * (1.0f / __builtin_sqrtf(128.0f));
  }
  lbarrier();
  /* the gated RMSNorm and the Q8 copy: wave w takes tokens w, w + 8 */
  for (u32 t = w; t < T; t += 8u) {
    const u32 l = lane();
    float o[4], s[4];
    for (u32 q = 0; q < 4u; q++) o[q] = gp_q[t][32u * q + l], s[q] = wave_sum_all(o[q] * o[q]);
    const float n3 = s[0] + s[1] + s[2] + s[3];
    for (u32 q = 0; q < 4u; q++) {
      const u32 jj = 32u * q + l;
      const float z = in[t * is + cd + h * 128u + jj];
      const float zg = sig_z ? (1.0f / (1.0f + __builtin_expf(-z))) : (z / (1.0f + __builtin_expf(-z)));
      const float y = o[q] * (1.0f / __builtin_sqrtf(n3 / 128.0f + aeps)) * nw[jj] * zg;
      if (out) out[t * os + h * 128u + jj] = y;
      if (oq) quant_wave(y, (h * 128u + 32u * q) >> 5, oq + t * qs, inner >> 5);
    }
  }
}
#undef GDN1P_KERNEL
#undef IE_GDN1P_TCAP
#endif /* !IE_MEGA */

/* The state after the accepted tokens of a verify run: the n records (tokens
 * 1 .. n) of ie_gdn1 / ie_gdn applied to the state slot of each linear layer
 * (which holds the state after token 0). One workgroup per (layer, value
 * head), the thread mapping of ie_gdn1; the update is its update, token by
 * token: st = st * decay, then st += k * delta as one fused multiply-add (as
 * the compiler fuses it there, where st * decay has another user). S: layer l
 * at S + l * sls floats, rec: layer l at rec + l * rls floats. */
KERNEL ie_gdn_replay(G float *S, const G float *rec, u32 nv, u32 mask, unsigned long sls, unsigned long rls) {
  const u32 l = wgid() / nv, h = wgid() % nv, t0 = tid(), j = t0 & 127u, half = t0 >> 7;
  G float *Sp = S + l * sls + (unsigned long)h * 16384u + half * 64u * 128u + j;
  const G float *rp = rec + l * rls;
  float st[64];
  for (u32 ii = 0; ii < 64u; ii++) st[ii] = Sp[ii * 128u];
  for (u32 mk_ = mask; mk_; mk_ &= mk_ - 1u) { /* the nodes t of the bits, ascending: record t - 1 (a chain: 1 .. k) */
    const u32 t = (u32)__builtin_ctz(mk_) - 1u;
    const G float *r = rp + ((unsigned long)t * nv + h) * GDN_RECF;
    const float decay = r[0], delta = r[GDN_RECD + j];
    const G float *k = r + GDN_RECK + half * 64u;
    for (u32 ii = 0; ii < 64u; ii++) {
      st[ii] = st[ii] * decay;
      st[ii] = __builtin_fmaf(k[ii], delta, st[ii]);
    }
  }
  for (u32 ii = 0; ii < 64u; ii++) Sp[ii * 128u] = st[ii];
}
/* High-occupancy coalesced NT GDN verify + tree + lazy-replay kernels (FP32 state: ie_gdn1p_nt,
 * FP16 state: ie_gdn1p_f16 + ie_gdn_replay_f16). Uses 8-wave 16x4 state layout matching ie_gdn1_t1_v6_f16r:
 * 16 rows x 4 contiguous cols/thread (100% coalesced 128-bit FP32 or 64-bit FP16 NT loads/stores),
 * 1-sweep fused chain loop, 1 barrier/token, in-place delta reuse on tree, ~110-135 VGPRs, 0 spills. */
#ifndef IE_MEGA
static LDS float g2_q[16][128];
static LDS float g2_k[16][128];
static LDS float g2_v[16][128]; /* holds v[t]; overwritten in-place with delta[t] on tree verify */
static LDS float g2_bd[16][2];
static LDS union {
  float r[16][8];
  gdn_f4 red[2][2][8][32]; /* double-buffered [b][0=pk, 1=po][wave][jc4] = 16,384 B */
} g2_u __attribute__((aligned(16)));

static inline __attribute__((always_inline)) void gdn1p_v2_body(
    const G float *in, G float *out, G u8 *oq, G float *ring, G float *S, const G float *cw, const G float *dtb,
    const G float *sa, const G float *nw, u32 pos, u32 cd, u32 nk, u32 nv, float eps, u32 T, u32 is, u32 os,
    u32 qs, u32 c, u32 wfrom, u32 rw, u32 ns, G float *rec, const G u8 *tr,
    const G float *lazy_rec, u32 lazy_mask, unsigned long rls, u32 r_idx, const int st_f16, const int nt) {
  const u32 h = wgid(), t0 = tid(), j = t0 & 127u, half = t0 >> 7, kh = h % nk, w = t0 >> 5, inner = nv * 128u;
  const u32 jc4 = lane(), jc = jc4 * 4u, rbase = w * 16u;
  const unsigned long slot = (unsigned long)nv * 16384u;
  const unsigned long h_off = (unsigned long)h * 16384u + (unsigned long)rbase * 128u + jc;
  const u32 ca = half ? nk * 128u + kh * 128u + j : kh * 128u + j, cv = 2u * nk * 128u + h * 128u + j;

  /* 1. Load state S[c] (16 rows x 4 cols per thread, coalesced 64-bit FP16 or 128-bit FP32 NT) */
  gdn_f4 st[16];
  if (pos || lazy_mask) {
    if (st_f16) {
      const G gdn_h4 *Sph4 = (const G gdn_h4 *)((const G f16 *)S + (unsigned long)c * slot + h_off);
#pragma unroll
      for (u32 rr = 0; rr < 16u; rr++) st[rr] = gdn_cvt4(nt ? __builtin_nontemporal_load(&Sph4[rr * 32u]) : Sph4[rr * 32u]);
    } else {
      const G gdn_f4 *Spf4 = (const G gdn_f4 *)(S + (unsigned long)c * slot + h_off);
#pragma unroll
      for (u32 rr = 0; rr < 16u; rr++) st[rr] = nt ? __builtin_nontemporal_load(&Spf4[rr * 32u]) : Spf4[rr * 32u];
    }
  } else {
#pragma unroll
    for (u32 rr = 0; rr < 16u; rr++) st[rr] = (gdn_f4)(0.0f);
  }

  /* 2. Apply pending lazy replay records before Phase 1 writes new records */
  if (lazy_mask && lazy_rec) {
    const G float *rp = lazy_rec + (unsigned long)r_idx * rls;
    for (u32 mk_ = lazy_mask; mk_; mk_ &= mk_ - 1u) {
      const u32 ut = (u32)__builtin_ctz(mk_) - 1u;
      const G float *r = rp + ((unsigned long)ut * nv + h) * GDN_RECF;
      const float decay = r[0];
      const gdn_f4 dl4 = *(const G gdn_f4 *)(r + GDN_RECD + jc);
      const G float *kr = r + GDN_RECK + rbase;
#pragma unroll
      for (u32 rr = 0; rr < 16u; rr++) {
        const float k = kr[rr];
        st[rr] = (gdn_f4){__builtin_fmaf(k, dl4[0], st[rr][0] * decay), __builtin_fmaf(k, dl4[1], st[rr][1] * decay),
                          __builtin_fmaf(k, dl4[2], st[rr][2] * decay), __builtin_fmaf(k, dl4[3], st[rr][3] * decay)};
      }
    }
    if (!(T > 0u && wfrom == 0u)) {
      if (st_f16) {
        G gdn_h4 *Sph4 = (G gdn_h4 *)((G f16 *)S + (unsigned long)c * slot + h_off);
#pragma unroll
        for (u32 rr = 0; rr < 16u; rr++) {
          const gdn_h4 hv = gdn_rnd4(st[rr]);
          if (nt) __builtin_nontemporal_store(hv, &Sph4[rr * 32u]);
          else Sph4[rr * 32u] = hv;
        }
      } else {
        G gdn_f4 *Spf4 = (G gdn_f4 *)(S + (unsigned long)c * slot + h_off);
#pragma unroll
        for (u32 rr = 0; rr < 16u; rr++) {
          if (nt) __builtin_nontemporal_store(st[rr], &Spf4[rr * 32u]);
          else Spf4[rr * 32u] = st[rr];
        }
      }
    }
    barrier();
  }

  /* 3. Phase 1: Conv + SiLU + L2 norm + beta/decay + ring update for all T tokens */
  for (u32 t = 0; t < T; t++) {
    const float a = tr ? conv_ch_tr(in, is, ring, cw, ca, t, pos, cd, tr) : conv_ch(in, is, ring, cw, ca, t, pos, cd, 0);
    const float vv = half ? 0.0f : tr ? conv_ch_tr(in, is, ring, cw, cv, t, pos, cd, tr) : conv_ch(in, is, ring, cw, cv, t, pos, cd, 0);
    const float ss = wave_sum_all(a * a);
    if (lane() == 0u) g2_u.r[t][w] = ss;
    if (half) g2_k[t][j] = a; else g2_q[t][j] = a;
    if (!half) g2_v[t][j] = vv;
  }
  if (t0 < T) {
    const G float *it = in + t0 * is;
    const float beta = sigmoidf(it[cd + inner + h]);
    const float al = it[cd + inner + nv + h] + dtb[h];
    const float sp = al > 20.0f ? al : __builtin_logf(1.0f + __builtin_expf(al));
    const float decay = __builtin_expf(sp * sa[h]);
    g2_bd[t0][0] = beta, g2_bd[t0][1] = decay;
    if (rec && t0) rec[((unsigned long)(t0 - 1u) * nv + h) * GDN_RECF] = decay;
  }
  if (rw) {
    for (u32 t = 0; t < T; t++) {
      if (h == kh) ring[((pos + t) & (GDN_RING - 1u)) * cd + ca] = in[t * is + ca];
      if (!half) ring[((pos + t) & (GDN_RING - 1u)) * cd + cv] = in[t * is + cv];
    }
  }
  lbarrier();
  const int sig_z = eps < 0.0f;
  const float aeps = sig_z ? -eps : eps;
  for (u32 t = 0; t < T; t++) {
    const float n2 = half ? (g2_u.r[t][4] + g2_u.r[t][5] + g2_u.r[t][6] + g2_u.r[t][7])
                          : (g2_u.r[t][0] + g2_u.r[t][1] + g2_u.r[t][2] + g2_u.r[t][3]);
    const float an = (half ? g2_k[t][j] : g2_q[t][j]) * (1.0f / __builtin_sqrtf(n2 + aeps));
    if (half) {
      g2_k[t][j] = an;
      if (rec && t) rec[((unsigned long)(t - 1u) * nv + h) * GDN_RECF + GDN_RECK + j] = an;
    } else {
      g2_q[t][j] = an;
    }
  }
  lbarrier();

  /* 4. Phase 2: State recurrence */
  if (!tr) {
    /* Chain verify: fused 1-sweep per token, 1 lbarrier per token */
    {
      const float d0 = g2_bd[0][1];
      gdn_f4 pk = (gdn_f4)(0.0f);
#pragma unroll
      for (u32 c4 = 0; c4 < 4u; c4++) {
        const gdn_f4 kk = *(const LDSP gdn_f4 *)(g2_k[0] + rbase + 4u * c4);
#pragma unroll
        for (u32 q = 0; q < 4u; q++) {
          const u32 rr = c4 * 4u + q;
          st[rr] = st[rr] * d0;
          pk += st[rr] * kk[q];
        }
      }
      g2_u.red[0][0][w][jc4] = pk;
    }
    lbarrier();
    for (u32 t = 0; t < T; t++) {
      const u32 b = t & 1u;
      const gdn_f4 pk0 = (g2_u.red[b][0][0][jc4] + g2_u.red[b][0][1][jc4]) + (g2_u.red[b][0][2][jc4] + g2_u.red[b][0][3][jc4]);
      const gdn_f4 pk1 = (g2_u.red[b][0][4][jc4] + g2_u.red[b][0][5][jc4]) + (g2_u.red[b][0][6][jc4] + g2_u.red[b][0][7][jc4]);
      const gdn_f4 vv4 = *(const LDSP gdn_f4 *)(g2_v[t] + jc);
      const gdn_f4 delta4 = (vv4 - (pk0 + pk1)) * g2_bd[t][0];
      G float *rt = rec && t ? rec + ((unsigned long)(t - 1u) * nv + h) * GDN_RECF : (G float *)0;
      if (rt && w == 0u) *(G gdn_f4 *)(rt + GDN_RECD + jc) = delta4;
      const int wr = t >= wfrom && (!rec || t == 0u);
      const unsigned long wslot = (unsigned long)((c + t) % ns) * slot + h_off;
      gdn_f4 po = (gdn_f4)(0.0f), pn = (gdn_f4)(0.0f);
      if (t + 1u < T) {
        const float dn = g2_bd[t + 1u][1];
#define G2_SWEEP2(WR)                                                                                                      \
  for (u32 c4 = 0; c4 < 4u; c4++) {                                                                                        \
    const gdn_f4 kkt = *(const LDSP gdn_f4 *)(g2_k[t] + rbase + 4u * c4);                                                  \
    const gdn_f4 qqt = *(const LDSP gdn_f4 *)(g2_q[t] + rbase + 4u * c4);                                                  \
    const gdn_f4 kkn = *(const LDSP gdn_f4 *)(g2_k[t + 1u] + rbase + 4u * c4);                                             \
    for (u32 q = 0; q < 4u; q++) {                                                                                         \
      const u32 rr = c4 * 4u + q;                                                                                          \
      st[rr] += delta4 * kkt[q];                                                                                           \
      if (WR) {                                                                                                            \
        if (st_f16) {                                                                                                      \
          G gdn_h4 *Swh = (G gdn_h4 *)((G f16 *)S + wslot);                                                                \
          const gdn_h4 hv = gdn_rnd4(st[rr]);                                                                              \
          if (nt) __builtin_nontemporal_store(hv, &Swh[rr * 32u]);                                                         \
          else Swh[rr * 32u] = hv;                                                                                         \
          st[rr] = gdn_cvt4(hv);                                                                                           \
        } else {                                                                                                           \
          G gdn_f4 *Swf = (G gdn_f4 *)(S + wslot);                                                                         \
          if (nt) __builtin_nontemporal_store(st[rr], &Swf[rr * 32u]);                                                     \
          else Swf[rr * 32u] = st[rr];                                                                                     \
        }                                                                                                                  \
      }                                                                                                                    \
      po += st[rr] * qqt[q];                                                                                               \
      st[rr] = st[rr] * dn;                                                                                                \
      pn += st[rr] * kkn[q];                                                                                               \
    }                                                                                                                      \
  }
        if (wr) { G2_SWEEP2(1) } else { G2_SWEEP2(0) }
#undef G2_SWEEP2
        g2_u.red[b ^ 1u][0][w][jc4] = pn;
      } else {
#define G2_SWEEP1(WR)                                                                                                      \
  for (u32 c4 = 0; c4 < 4u; c4++) {                                                                                        \
    const gdn_f4 kkt = *(const LDSP gdn_f4 *)(g2_k[t] + rbase + 4u * c4);                                                  \
    const gdn_f4 qqt = *(const LDSP gdn_f4 *)(g2_q[t] + rbase + 4u * c4);                                                  \
    for (u32 q = 0; q < 4u; q++) {                                                                                         \
      const u32 rr = c4 * 4u + q;                                                                                          \
      st[rr] += delta4 * kkt[q];                                                                                           \
      if (WR) {                                                                                                            \
        if (st_f16) {                                                                                                      \
          G gdn_h4 *Swh = (G gdn_h4 *)((G f16 *)S + wslot);                                                                \
          const gdn_h4 hv = gdn_rnd4(st[rr]);                                                                              \
          if (nt) __builtin_nontemporal_store(hv, &Swh[rr * 32u]);                                                         \
          else Swh[rr * 32u] = hv;                                                                                         \
          st[rr] = gdn_cvt4(hv);                                                                                           \
        } else {                                                                                                           \
          G gdn_f4 *Swf = (G gdn_f4 *)(S + wslot);                                                                         \
          if (nt) __builtin_nontemporal_store(st[rr], &Swf[rr * 32u]);                                                     \
          else Swf[rr * 32u] = st[rr];                                                                                     \
        }                                                                                                                  \
      }                                                                                                                    \
      po += st[rr] * qqt[q];                                                                                               \
    }                                                                                                                      \
  }
        if (wr) { G2_SWEEP1(1) } else { G2_SWEEP1(0) }
#undef G2_SWEEP1
      }
      g2_u.red[b][1][w][jc4] = po;
      lbarrier();
      if (w == 0u) {
        const gdn_f4 o0 = (g2_u.red[b][1][0][jc4] + g2_u.red[b][1][1][jc4]) + (g2_u.red[b][1][2][jc4] + g2_u.red[b][1][3][jc4]);
        const gdn_f4 o1 = (g2_u.red[b][1][4][jc4] + g2_u.red[b][1][5][jc4]) + (g2_u.red[b][1][6][jc4] + g2_u.red[b][1][7][jc4]);
        *(LDSP gdn_f4 *)(g2_q[t] + jc) = (o0 + o1) * (1.0f / __builtin_sqrtf(128.0f));
      }
    }
  } else {
    /* Tree verify: reload cached root state on non-linear branch, replay ancestors from g2_v (in-place delta) */
    for (u32 t = 0; t < T; t++) {
      const float beta = g2_bd[t][0], decay = g2_bd[t][1];
      G float *rt = rec && t ? rec + ((unsigned long)(t - 1u) * nv + h) * GDN_RECF : (G float *)0;
      if (t && tr[TR_PAR + t] != t - 1u) {
        const u32 pa = tr[TR_PAR + t];
        if (st_f16) {
          const G gdn_h4 *Sph4 = (const G gdn_h4 *)((const G f16 *)S + (unsigned long)c * slot + h_off);
#pragma unroll
          for (u32 rr = 0; rr < 16u; rr++) st[rr] = gdn_cvt4(Sph4[rr * 32u]);
        } else {
          const G gdn_f4 *Spf4 = (const G gdn_f4 *)(S + (unsigned long)c * slot + h_off);
#pragma unroll
          for (u32 rr = 0; rr < 16u; rr++) st[rr] = Spf4[rr * 32u];
        }
        for (u32 mk_ = pa ? tr_anc(tr, pa) : 0u; mk_; mk_ &= mk_ - 1u) {
          const u32 u = (u32)__builtin_ctz(mk_);
          const float du = g2_bd[u][1];
          const gdn_f4 dl4 = *(const LDSP gdn_f4 *)(g2_v[u] + jc);
#pragma unroll
          for (u32 c4 = 0; c4 < 4u; c4++) {
            const gdn_f4 kku = *(const LDSP gdn_f4 *)(g2_k[u] + rbase + 4u * c4);
#pragma unroll
            for (u32 q = 0; q < 4u; q++) {
              const u32 rr = c4 * 4u + q;
              const float k = kku[q];
              st[rr] = (gdn_f4){__builtin_fmaf(k, dl4[0], st[rr][0] * du), __builtin_fmaf(k, dl4[1], st[rr][1] * du),
                                __builtin_fmaf(k, dl4[2], st[rr][2] * du), __builtin_fmaf(k, dl4[3], st[rr][3] * du)};
            }
          }
        }
      }
      gdn_f4 pk = (gdn_f4)(0.0f);
#pragma unroll
      for (u32 c4 = 0; c4 < 4u; c4++) {
        const gdn_f4 kkt = *(const LDSP gdn_f4 *)(g2_k[t] + rbase + 4u * c4);
#pragma unroll
        for (u32 q = 0; q < 4u; q++) {
          const u32 rr = c4 * 4u + q;
          st[rr] = st[rr] * decay;
          pk += st[rr] * kkt[q];
        }
      }
      g2_u.red[0][0][w][jc4] = pk;
      lbarrier();
      const gdn_f4 pk0 = (g2_u.red[0][0][0][jc4] + g2_u.red[0][0][1][jc4]) + (g2_u.red[0][0][2][jc4] + g2_u.red[0][0][3][jc4]);
      const gdn_f4 pk1 = (g2_u.red[0][0][4][jc4] + g2_u.red[0][0][5][jc4]) + (g2_u.red[0][0][6][jc4] + g2_u.red[0][0][7][jc4]);
      const gdn_f4 vv4 = *(const LDSP gdn_f4 *)(g2_v[t] + jc);
      const gdn_f4 delta4 = (vv4 - (pk0 + pk1)) * beta;
      if (rt && w == 0u) *(G gdn_f4 *)(rt + GDN_RECD + jc) = delta4;
      lbarrier();
      if (w == 0u) *(LDSP gdn_f4 *)(g2_v[t] + jc) = delta4; /* save delta in-place for descendant replays */
      const int wr = t >= wfrom && (!rec || t == 0u);
      const unsigned long wslot = (unsigned long)((c + t) % ns) * slot + h_off;
      gdn_f4 po = (gdn_f4)(0.0f);
#pragma unroll
      for (u32 c4 = 0; c4 < 4u; c4++) {
        const gdn_f4 kkt = *(const LDSP gdn_f4 *)(g2_k[t] + rbase + 4u * c4);
        const gdn_f4 qqt = *(const LDSP gdn_f4 *)(g2_q[t] + rbase + 4u * c4);
#pragma unroll
        for (u32 q = 0; q < 4u; q++) {
          const u32 rr = c4 * 4u + q;
          st[rr] += delta4 * kkt[q];
          if (wr) {
            if (st_f16) {
              const gdn_h4 hv = gdn_rnd4(st[rr]);
              ((G gdn_h4 *)((G f16 *)S + wslot))[rr * 32u] = hv;
              st[rr] = gdn_cvt4(hv);
            } else ((G gdn_f4 *)(S + wslot))[rr * 32u] = st[rr];
          }
          po += st[rr] * qqt[q];
        }
      }
      g2_u.red[0][1][w][jc4] = po;
      lbarrier();
      if (w == 0u) {
        const gdn_f4 o0 = (g2_u.red[0][1][0][jc4] + g2_u.red[0][1][1][jc4]) + (g2_u.red[0][1][2][jc4] + g2_u.red[0][1][3][jc4]);
        const gdn_f4 o1 = (g2_u.red[0][1][4][jc4] + g2_u.red[0][1][5][jc4]) + (g2_u.red[0][1][6][jc4] + g2_u.red[0][1][7][jc4]);
        *(LDSP gdn_f4 *)(g2_q[t] + jc) = (o0 + o1) * (1.0f / __builtin_sqrtf(128.0f));
      }
    }
  }
  lbarrier();

  /* 5. Phase 3: Gated RMSNorm + Q8 output (wave w handles tokens w, w + 8) */
  for (u32 t = w; t < T; t += 8u) {
    const u32 l = lane();
    float o[4], s[4];
    for (u32 q = 0; q < 4u; q++) o[q] = g2_q[t][32u * q + l], s[q] = wave_sum_all(o[q] * o[q]);
    const float n3 = s[0] + s[1] + s[2] + s[3];
    for (u32 q = 0; q < 4u; q++) {
      const u32 jj = 32u * q + l;
      const float z = in[t * is + cd + h * 128u + jj];
      const float zg = sig_z ? (1.0f / (1.0f + __builtin_expf(-z))) : (z / (1.0f + __builtin_expf(-z)));
      const float y = o[q] * (1.0f / __builtin_sqrtf(n3 / 128.0f + aeps)) * nw[jj] * zg;
      if (out) out[t * os + h * 128u + jj] = y;
      if (oq) quant_wave(y, (h * 128u + 32u * q) >> 5, oq + t * qs, inner >> 5);
    }
  }
}

KERNEL __attribute__((amdgpu_waves_per_eu(8, 16))) ie_gdn1p_nt(const G float *in, G float *out, G u8 *oq, G float *ring, G float *S, const G float *cw, const G float *dtb,
                   const G float *sa, const G float *nw, u32 pos, u32 cd, u32 nk, u32 nv, float eps, u32 T, u32 is, u32 os,
                   u32 qs, u32 c, u32 wfrom, u32 rw, u32 ns, G float *rec, const G u8 *tr,
                   const G float *lazy_rec, u32 lazy_mask, unsigned long rls, u32 r_idx) {
  gdn1p_v2_body(in, out, oq, ring, S, cw, dtb, sa, nw, pos, cd, nk, nv, eps, T, is, os, qs, c, wfrom, rw, ns, rec, tr,
                lazy_rec, lazy_mask, rls, r_idx, 0, 1);
}

KERNEL __attribute__((amdgpu_waves_per_eu(8, 16))) ie_gdn1p_f16(const G float *in, G float *out, G u8 *oq, G float *ring, G float *S, const G float *cw, const G float *dtb,
                    const G float *sa, const G float *nw, u32 pos, u32 cd, u32 nk, u32 nv, float eps, u32 T, u32 is, u32 os,
                    u32 qs, u32 c, u32 wfrom, u32 rw, u32 ns, G float *rec, const G u8 *tr,
                    const G float *lazy_rec, u32 lazy_mask, unsigned long rls, u32 r_idx) {
  gdn1p_v2_body(in, out, oq, ring, S, cw, dtb, sa, nw, pos, cd, nk, nv, eps, T, is, os, qs, c, wfrom, rw, ns, rec, tr,
                lazy_rec, lazy_mask, rls, r_idx, 1, 1);
}
#endif /* !IE_MEGA */

/* FP16-state GDN replay (matches b->st layer stride in floats: layer l starts at (G f16 *)(S + l * sls)). */
KERNEL ie_gdn_replay_f16(G float *S, const G float *rec, u32 nv, u32 mask, unsigned long sls, unsigned long rls) {
  const u32 l = wgid() / nv, h = wgid() % nv, t0 = tid(), w = t0 >> 5, jc4 = lane(), jc = jc4 * 4u, rbase = w * 16u;
  G gdn_h4 *Sph4 = (G gdn_h4 *)((G f16 *)(S + l * sls) + (unsigned long)h * 16384u + (unsigned long)rbase * 128u + jc);
  const G float *rp = rec + l * rls;
  gdn_f4 st[16];
#pragma unroll
  for (u32 rr = 0; rr < 16u; rr++) st[rr] = gdn_cvt4(__builtin_nontemporal_load(&Sph4[rr * 32u]));
  for (u32 mk_ = mask; mk_; mk_ &= mk_ - 1u) {
    const u32 t = (u32)__builtin_ctz(mk_) - 1u;
    const G float *r = rp + ((unsigned long)t * nv + h) * GDN_RECF;
    const float decay = r[0];
    const gdn_f4 dl4 = *(const G gdn_f4 *)(r + GDN_RECD + jc);
    const G float *kr = r + GDN_RECK + rbase;
#pragma unroll
    for (u32 rr = 0; rr < 16u; rr++) {
      const float k = kr[rr];
      st[rr] = (gdn_f4){__builtin_fmaf(k, dl4[0], st[rr][0] * decay), __builtin_fmaf(k, dl4[1], st[rr][1] * decay),
                        __builtin_fmaf(k, dl4[2], st[rr][2] * decay), __builtin_fmaf(k, dl4[3], st[rr][3] * decay)};
    }
  }
#pragma unroll
  for (u32 rr = 0; rr < 16u; rr++) __builtin_nontemporal_store(gdn_rnd4(st[rr]), &Sph4[rr * 32u]);
}


/* (ie_gdn) Workgroup (h, cq): value head h, value columns 32 cq .. 32 cq + 31
 * (4 workgroups per head: more workgroups than heads keeps the GPU busy).
 * Wave w holds the state rows (key dims) 16 w .. 16 w + 15 of these columns:
 * lane l, column j = 32 cq + l, 16 state values in registers. The conv, L2
 * norm and gates are computed by every workgroup of the head (cheap); the
 * output o (before the gated norm) goes to out, and ie_gnorm then does the
 * gated RMSNorm, which needs the whole head. */
#define GD_SPLIT 4u
static LDS float gd_p8[8][32], gd_v32[32];
KERNEL ie_gdn(const G float *in, G float *out, G float *ring, G float *S, const G float *cw, const G float *dtb,
              const G float *sa, u32 pos, u32 cd, u32 nk, u32 nv, float eps, u32 T, u32 is, u32 os, u32 c, u32 wfrom,
              u32 rw, u32 ns, G float *rec) {
  const u32 h = wgid() / GD_SPLIT, cq = wgid() % GD_SPLIT, t0 = tid(), w = t0 >> 5, l = lane(), kh = h % nk;
  const u32 j128 = t0 & 127u, half = t0 >> 7, inner = nv * 128u;
  const unsigned long slot = (unsigned long)nv * 16384u, own = (unsigned long)h * 16384u + (16u * w) * 128u + 32u * cq + l;
  /* the state loads first: they do not depend on the conv, so their
   * memory latency overlaps it */
  const int st_f16 = (ns & 0x80000000u) != 0u;
  ns &= 0x7FFFFFFFu;
  float st[16];
  if (st_f16) {
    const G f16 *Sh = (const G f16 *)S;
    for (u32 ii = 0; ii < 16u; ii++) st[ii] = pos ? (float)Sh[c * slot + own + ii * 128u] : 0.0f;
  } else {
    for (u32 ii = 0; ii < 16u; ii++) st[ii] = pos ? S[c * slot + own + ii * 128u] : 0.0f;
  }
  for (u32 t = 0; t < T; t++) {
    const G float *it = in + t * is;
    /* conv + SiLU: threads < 128 do q (channel kh*128 + j128), threads >=
     * 128 do k; threads < 32 also v (this workgroup's 32 columns). Ring
     * writers: q and k by workgroup (kh, 0), v by its workgroup. */
    const float a = conv_ch(in, is, ring, cw, half ? nk * 128u + kh * 128u + j128 : kh * 128u + j128, t, pos, cd,
                            rw && h == kh && cq == 0u);
    const float vv = t0 < 32u ? conv_ch(in, is, ring, cw, 2u * nk * 128u + h * 128u + 32u * cq + t0, t, pos, cd, rw) : 0.0f;
    /* L2 norm of q (waves 0-3) and k (waves 4-7): x / sqrt(sum x^2 + eps) */
    const float ss = wave_sum_all(a * a);
    if (lane() == 0u) gd_r[w] = ss;
    barrier();
    const float n2 = half ? gd_r[4] + gd_r[5] + gd_r[6] + gd_r[7] : gd_r[0] + gd_r[1] + gd_r[2] + gd_r[3];
    const float an = a * (1.0f / __builtin_sqrtf(n2 + eps));
    G float *rt = rec && t ? rec + ((unsigned long)(t - 1u) * nv + h) * GDN_RECF : (G float *)0; /* this token's record (k and decay: by workgroup cq 0) */
    if (half) {
      gd_k[j128] = an;
      if (rt && cq == 0u) rt[GDN_RECK + j128] = an;
    } else gd_q[j128] = an;
    if (t0 < 32u) gd_v32[t0] = vv;
    const float beta = sigmoidf(it[cd + inner + h]);
    const float al = it[cd + inner + nv + h] + dtb[h];
    const float sp = al > 20.0f ? al : __builtin_logf(1.0f + __builtin_expf(al));
    const float decay = __builtin_expf(sp * sa[h]);
    if (rt && cq == 0u && t0 == 0u) rt[0] = decay;
    barrier();
    float pk = 0.0f;
    for (u32 ii = 0; ii < 16u; ii++) {
      st[ii] = st[ii] * decay;
      pk += st[ii] * gd_k[16u * w + ii];
    }
    gd_p8[w][l] = pk;
    barrier();
    float kv = 0.0f;
    for (u32 x = 0; x < 8u; x++) kv += gd_p8[x][l];
    const float delta = (gd_v32[l] - kv) * beta;
    if (rt && w == 0u) rt[GDN_RECD + 32u * cq + l] = delta;
    barrier();
    float po = 0.0f;
    const int wr = t >= wfrom && (!rec || t == 0u); /* uniform; with records only token 0's state is kept */
    if (st_f16 && wr) {
      G f16 *Swh = (G f16 *)S + ((c + t) % ns) * slot + own;
      for (u32 ii = 0; ii < 16u; ii++) {
        st[ii] += gd_k[16u * w + ii] * delta;
        Swh[ii * 128u] = (f16)st[ii];
        po += st[ii] * gd_q[16u * w + ii];
      }
    } else {
      G float *Sw = S + ((c + t) % ns) * slot + own;
      for (u32 ii = 0; ii < 16u; ii++) {
        st[ii] += gd_k[16u * w + ii] * delta;
        if (wr) Sw[ii * 128u] = st[ii];
        po += st[ii] * gd_q[16u * w + ii];
      }
    }
    gd_p8[w][l] = po;
    barrier();
    if (w == 0u) {
      float o = 0.0f;
      for (u32 x = 0; x < 8u; x++) o += gd_p8[x][l];
      out[t * os + h * 128u + 32u * cq + l] = o * (1.0f / __builtin_sqrtf(128.0f));
    }
    barrier(); /* the LDS of this token is read before the next token writes it */
  }
}

/* The gated RMSNorm of the linear attention output, in place: per value
 * head (128 values) y = rmsnorm(o) * nw * silu(z), z from the input row (in
 * + cd); and the Q8 copy. Wave w of workgroup (g, token y) does head 8 g +
 * w; lane l holds the values l, l + 32, l + 64, l + 96 (one per Q8 block). */
KERNEL ie_gnorm(G float *out, const G float *in, const G float *nw, G u8 *oq, u32 nv, u32 cd, float eps, u32 is, u32 os,
                u32 qs) {
#ifndef IE_MEGA
  const int skip_f32 = (nv >> 31) != 0u;
  nv &= 0x7FFFFFFFu;
#endif
  out = TOK(out, os), in = TOKC(in, is), oq = TOK(oq, qs);
  const u32 h = wgid() * 8u + (tid() >> 5), l = lane();
  if (h >= nv) return; /* whole waves */
  float o[4], s2 = 0.0f;
  for (u32 q = 0; q < 4u; q++) o[q] = out[h * 128u + 32u * q + l], s2 += o[q] * o[q];
  s2 = wave_sum_all(s2);
  const int sig_z = eps < 0.0f;
  const float aeps = sig_z ? -eps : eps;
  const float r = 1.0f / __builtin_sqrtf(s2 / 128.0f + aeps);
  for (u32 q = 0; q < 4u; q++) {
    const u32 jj = 32u * q + l;
    const float z = in[cd + h * 128u + jj];
    const float zg = sig_z ? (1.0f / (1.0f + __builtin_expf(-z))) : (z / (1.0f + __builtin_expf(-z)));
    const float y = o[q] * r * nw[jj] * zg;
#ifdef IE_MEGA
    out[h * 128u + jj] = y;
#else
    if (!skip_f32 || !oq) out[h * 128u + jj] = y;
#endif
    if (oq) quant_wave(y, (h * 128u + 32u * q) >> 5, oq, (nv * 128u) >> 5);
  }
}

/* ---- Linear attention of a prompt chunk, the chunked (parallel) form ----
 * For a block of GC tokens with start state S0 (S[i][j], i key, j value),
 * gamma_t = the product of the decays g of tokens 1 .. t of the block:
 *   delta_t = beta_t (v_t - gamma_t S0^T k_t - sum_{s<t} (gamma_t/gamma_s) (k_t.k_s) delta_s)
 * so Delta = U - W S0 with U = Tm diag(beta) V, W = Tm diag(beta gamma) K,
 * Tm = (I + L)^-1, L[t][s] = beta_t (gamma_t/gamma_s) k_t.k_s (s < t): U and
 * W do not depend on S0. Then
 *   O = diag(gamma) Q S0 + M Delta,  M[t][s] = (gamma_t/gamma_s) q_t.k_s (s <= t)
 *   S_new = gamma_n S0 + K^T diag(gamma_n / gamma) Delta.
 * (tools/gdn_chunk.py checks the identity against the token recurrence.)
 * Scratch (global, per run): qk[t][nk][256] (q (times 1/sqrt(128)) | k, L2
 * normed), vv[t][nv][128], bg[t][nv][2] (beta, log g), U, W [t][nv][128],
 * Mb[block][nv][GC][GC], Gc[t][nv] (cumulative log g in the block). */
#define GC 32u
typedef float f4 __attribute__((ext_vector_type(4)));
/* 1: conv + SiLU of all channels, L2 norms, beta and log g; workgroup y = token y */
KERNEL ie_gdn_prep(const G float *in, const G float *ring, const G float *cw, const G float *dtb, const G float *sa,
                   u32 pos, u32 cd, u32 nk, u32 nv, float eps, u32 is, G float *qk, G float *vv, G float *bg) {
  const u32 t = tokid(), inner = nv * 128u, nq = nk * 128u;
  const G float *it = in + t * is;
  for (u32 c = tid(); c < cd; c += NT) {
    float acc = 0.0f;
    for (u32 j = 0; j < 4u; j++) acc += conv_in(in, is, ring, c, t, 3u - j, pos, cd) * cw[c * 4u + j];
    const float y = acc / (1.0f + __builtin_expf(-acc));
    if (c < 2u * nq) {
      const u32 isk = c >= nq, cc = isk ? c - nq : c;
      qk[((unsigned long)t * nk + cc / 128u) * 256u + isk * 128u + cc % 128u] = y;
    } else {
      vv[(unsigned long)t * inner + (c - 2u * nq)] = y;
    }
  }
  for (u32 h = tid(); h < nv; h += NT) {
    const float al = it[cd + inner + nv + h] + dtb[h];
    const float sp = al > 20.0f ? al : __builtin_logf(1.0f + __builtin_expf(al));
    bg[((unsigned long)t * nv + h) * 2u] = 1.0f / (1.0f + __builtin_expf(-it[cd + inner + h]));
    bg[((unsigned long)t * nv + h) * 2u + 1u] = sp * sa[h];
  }
  barrier(); /* the conv outputs of this workgroup are visible to it */
  const u32 w = tid() >> 5, l = lane();
  for (u32 hh = w; hh < 2u * nk; hh += 8u) { /* q of key head hh / 2 (even) or its k (odd) */
    G float *x = qk + ((unsigned long)t * nk + hh / 2u) * 256u + (hh & 1u) * 128u;
    float v4[4], ss = 0.0f;
    for (u32 q = 0; q < 4u; q++) v4[q] = x[l + 32u * q], ss += v4[q] * v4[q];
    ss = wave_sum_all(ss);
    const float r = (1.0f / __builtin_sqrtf(ss + eps)) * ((hh & 1u) ? 1.0f : 1.0f / __builtin_sqrtf(128.0f));
    for (u32 q = 0; q < 4u; q++) x[l + 32u * q] = v4[q] * r;
  }
}

/* 2: U, W and M of block b for value head h (workgroup h + nv b) */
static LDS float wy_k[GC][132] __attribute__((aligned(16))), wy_q[GC][132] __attribute__((aligned(16))), wy_L[GC][GC] __attribute__((aligned(16))), wy_G[GC], wy_b[GC], wy_lg[GC];
/* rows of 132: 16-byte reads of 8 lanes (8 rows) fall on different banks */
KERNEL ie_gdn_wy(const G float *qk, const G float *vv, const G float *bg, G float *U, G float *W, G float *Mb, G float *Gc,
                 u32 T, u32 nk, u32 nv) {
  const u32 h = wgid() % nv, b = wgid() / nv, t0 = b * GC, n = T - t0 < GC ? T - t0 : GC, kh = h % nk, th = tid();
  {
    f4 q4[4], k4[4];
#pragma unroll
    for (u32 k = 0; k < 4u; k++) { /* float4 e: row e / 32, dims 4 (e % 32) .. + 3 */
      const u32 e = th + NT * k, r = e >> 5;
      const G float *src = qk + ((unsigned long)(t0 + r) * nk + kh) * 256u + 4u * (e & 31u);
      q4[k] = r < n ? *(const G f4 *)src : (f4){0.0f, 0.0f, 0.0f, 0.0f};
      k4[k] = r < n ? *(const G f4 *)(src + 128u) : (f4){0.0f, 0.0f, 0.0f, 0.0f};
    }
#pragma unroll
    for (u32 k = 0; k < 4u; k++) {
      const u32 e = th + NT * k;
      *(LDSP f4 *)&wy_q[e >> 5][4u * (e & 31u)] = q4[k];
      *(LDSP f4 *)&wy_k[e >> 5][4u * (e & 31u)] = k4[k];
    }
  }
  if (th < GC) {
    wy_b[th] = th < n ? bg[((unsigned long)(t0 + th) * nv + h) * 2u] : 0.0f;
    wy_lg[th] = th < n ? bg[((unsigned long)(t0 + th) * nv + h) * 2u + 1u] : 0.0f;
  }
  lbarrier();
  if (th < GC) { /* cumulative log decay in the block */
    float G0 = 0.0f;
    for (u32 r = 0; r <= th; r++) G0 += wy_lg[r];
    wy_G[th] = G0;
    if (th < n) Gc[(unsigned long)(t0 + th) * nv + h] = G0;
  }
  lbarrier();
  /* L (strictly lower) and M (lower with the diagonal): thread e does pairs e, e + 256, .. */
  for (u32 e = th; e < GC * GC; e += NT) {
    const u32 r = e / GC, c = e % GC;
    float kk = 0.0f, qq = 0.0f;
    if (r < n && c <= r) {
      float kk2 = 0.0f, qq2 = 0.0f;
#pragma unroll 4
      for (u32 i = 0; i < 128u; i += 8u) {
        const f4 a0 = *(const LDSP f4 *)&wy_k[r][i], a1 = *(const LDSP f4 *)&wy_k[r][i + 4u];
        const f4 q0 = *(const LDSP f4 *)&wy_q[r][i], q1 = *(const LDSP f4 *)&wy_q[r][i + 4u];
        const f4 c0 = *(const LDSP f4 *)&wy_k[c][i], c1 = *(const LDSP f4 *)&wy_k[c][i + 4u];
        kk += a0.x * c0.x + a0.y * c0.y + a0.z * c0.z + a0.w * c0.w;
        kk2 += a1.x * c1.x + a1.y * c1.y + a1.z * c1.z + a1.w * c1.w;
        qq += q0.x * c0.x + q0.y * c0.y + q0.z * c0.z + q0.w * c0.w;
        qq2 += q1.x * c1.x + q1.y * c1.y + q1.z * c1.z + q1.w * c1.w;
      }
      kk += kk2, qq += qq2;
    }
    const float dec = r < n && c <= r ? __builtin_expf(wy_G[r] - wy_G[c]) : 0.0f;
    wy_L[r][c] = c < r ? wy_b[r] * dec * kk : 0.0f;
    Mb[(((unsigned long)b * nv + h) * GC + r) * GC + c] = dec * qq;
  }
  lbarrier();
  /* forward substitution, one column per thread: column th of [beta V | beta gamma K] */
  float x[GC];
  const int isw = th >= 128u;
  const u32 j = th & 127u;
#pragma unroll
  for (u32 r = 0; r < GC; r++) {
    x[r] = 0.0f;
    if (r < n) { /* uniform */
      float acc = isw ? wy_b[r] * __builtin_expf(wy_G[r]) * wy_k[r][j] : wy_b[r] * vv[((unsigned long)(t0 + r) * nv + h) * 128u + j];
#pragma unroll
      for (u32 c = 0; c < r; c++) acc -= wy_L[r][c] * x[c];
      x[r] = acc;
      (isw ? W : U)[((unsigned long)(t0 + r) * nv + h) * 128u + j] = acc;
    }
  }
}

/* 3: the blocks in order, for value head h and its value columns 32 cq ..
 * 32 cq + 31 (workgroup 4 h + cq): the columns of the state do not depend on
 * each other, so 4 workgroups share a head. Wave w owns the 4 columns
 * 32 cq + 4 w + a (a < 4); lane l holds the state of the key dims 4 l + k
 * (k < 4): st[4 k + a] = S[4 l + k][32 cq + 4 w + a]. A product X S0 (X:
 * 32 rows of 128) is then a sum over the 32 lanes, done as a reduce-scatter
 * with DPP: no exchange between waves, and the LDS reads of X rows are
 * 16 bytes per lane, consecutive (no broadcast). Writes the output o (before
 * the gated norm) of every token and the state after the last token to
 * slot (c + T - 1) % ns. */
static LDS float sq_w[GC][128] __attribute__((aligned(16))), sq_q[GC][128] __attribute__((aligned(16))),
    sq_k[GC][128] __attribute__((aligned(16))), sq_d[8][GC][4] __attribute__((aligned(16))), sq_m[GC][GC + 1u], sq_G[GC];
static inline int xor_i(int v, u32 m) { /* the value of lane (this lane ^ m) */
  switch (m) { /* DPP row_xmask:m = 0x160 + m */
    case 16: return xrow_i(v);
    case 8: return __builtin_amdgcn_update_dpp(0, v, 0x168, 0xF, 0xF, true);
    case 4: return __builtin_amdgcn_update_dpp(0, v, 0x164, 0xF, 0xF, true);
    case 2: return __builtin_amdgcn_update_dpp(0, v, 0x162, 0xF, 0xF, true);
    default: return __builtin_amdgcn_update_dpp(0, v, 0x161, 0xF, 0xF, true);
  }
}
/* p[a] = sum over the 128 key dims of x[r][i] S[i][col a] for the row r =
 * rho(l) = 16 (l & 1) + (l >> 1) of this lane (a permutation of the rows):
 * per lane, partial sums over its 4 key dims, for 16 rows at a time (fewer
 * registers); 4 halving steps (step m: the lanes with bit m keep the upper
 * half of the rows and send the lower half to lane ^ m) leave row l >> 1 in
 * the lanes l and l ^ 1, which then add their values. */
static inline void sq_prod(const LDSP float (*x)[128], const float *st, u32 l, float *p) {
#pragma unroll
  for (u32 hf = 0; hf < 2u; hf++) {
    float acc[64];
#pragma unroll
    for (u32 r = 0; r < 16u; r++) {
      const f4 v = *(const LDSP f4 *)&x[16u * hf + r][4u * l];
#pragma unroll
      for (u32 a = 0; a < 4u; a++) acc[4u * r + a] = v.x * st[a] + v.y * st[4u + a] + v.z * st[8u + a] + v.w * st[12u + a];
    }
#pragma unroll
    for (u32 m = 16u, R = 16u; m >= 2u; m >>= 1, R >>= 1) {
      const int up = (l & m) != 0u;
#pragma unroll
      for (u32 r = 0; r < R / 2u; r++)
#pragma unroll
        for (u32 a = 0; a < 4u; a++) {
          const float lo = acc[4u * r + a], hi = acc[4u * (r + R / 2u) + a];
          acc[4u * r + a] = (up ? hi : lo) + I2F(xor_i(F2I(up ? lo : hi), m));
        }
    }
#pragma unroll
    for (u32 a = 0; a < 4u; a++) {
      const float v = acc[a] + I2F(xor_i(F2I(acc[a]), 1u));
      if ((l & 1u) == hf) p[a] = v;
    }
  }
}
/* 32 rows of 128 floats (rows r < n; row r at src + r * rs) into registers:
 * thread th holds the float4 number th + NT k (row (th + NT k) / 32) */
static inline void sq_ld(f4 *x, const G float *src, unsigned long rs, u32 n, u32 th) {
#pragma unroll
  for (u32 k = 0; k < 4u; k++) {
    const u32 e = th + NT * k, r = e >> 5;
    x[k] = r < n ? *(const G f4 *)(src + r * rs + 4u * (e & 31u)) : (f4){0.0f, 0.0f, 0.0f, 0.0f};
  }
}
static inline void sq_st(LDSP float (*dst)[128], const f4 *x, u32 th) {
#pragma unroll
  for (u32 k = 0; k < 4u; k++) {
    const u32 e = th + NT * k;
    *(LDSP f4 *)&dst[e >> 5][4u * (e & 31u)] = x[k];
  }
}
KERNEL ie_gdn_seq(const G float *qk, const G float *U, const G float *W, const G float *Mb, const G float *Gc, G float *out,
                  u32 os, G float *S, u32 c, u32 ns, u32 pos, u32 T, u32 nk, u32 nv) {
  const u32 h = wgid() / GD_SPLIT, cq = wgid() % GD_SPLIT, kh = h % nk, th = tid(), w = th >> 5, l = lane();
  const u32 col = 32u * cq + 4u * w, rl = 16u * (l & 1u) + (l >> 1); /* this wave's first column; this lane's row (sq_prod) */
  const unsigned long slot = (unsigned long)nv * 16384u, own = (unsigned long)h * 16384u + (4u * l) * 128u + col;
  const unsigned long wrs = (unsigned long)nv * 128u, qrs = (unsigned long)nk * 256u;
  float st[16];
#pragma unroll
  for (u32 k = 0; k < 4u; k++)
#pragma unroll
    for (u32 a = 0; a < 4u; a++) st[4u * k + a] = pos ? S[c * slot + own + k * 128u + a] : 0.0f;
  /* the next block's inputs are loaded into registers one block ahead */
  f4 rw[4], rq[4], rk[4];
  float ru[4], rm[4], rg;
  {
    const u32 n = T < GC ? T : GC;
    sq_ld(rw, W + (unsigned long)h * 128u, wrs, n, th);
    sq_ld(rq, qk + (unsigned long)kh * 256u, qrs, n, th);
    sq_ld(rk, qk + (unsigned long)kh * 256u + 128u, qrs, n, th);
#pragma unroll
    for (u32 a = 0; a < 4u; a++) ru[a] = rl < n ? U[(unsigned long)rl * wrs + h * 128u + col + a] : 0.0f;
#pragma unroll
    for (u32 k = 0; k < 4u; k++) rm[k] = Mb[(unsigned long)h * GC * GC + th + NT * k];
    rg = th < n ? Gc[(unsigned long)th * nv + h] : 0.0f;
  }
  for (u32 b = 0, t0 = 0; t0 < T; b++, t0 += GC) {
    const u32 n = T - t0 < GC ? T - t0 : GC, t1 = t0 + GC, n1 = t1 < T ? (T - t1 < GC ? T - t1 : GC) : 0u;
    sq_st(sq_w, rw, th);
    sq_st(sq_q, rq, th);
    sq_st(sq_k, rk, th);
#pragma unroll
    for (u32 k = 0; k < 4u; k++) {
      const u32 e = th + NT * k;
      sq_m[e >> 5][e & 31u] = rm[k];
    }
    if (th < GC) sq_G[th] = rg;
    float u[4];
#pragma unroll
    for (u32 a = 0; a < 4u; a++) u[a] = ru[a];
    lbarrier();
    if (n1) { /* uniform: prefetch the next block */
      sq_ld(rw, W + (unsigned long)t1 * wrs + h * 128u, wrs, n1, th);
      sq_ld(rq, qk + (unsigned long)t1 * qrs + kh * 256u, qrs, n1, th);
      sq_ld(rk, qk + (unsigned long)t1 * qrs + kh * 256u + 128u, qrs, n1, th);
#pragma unroll
      for (u32 a = 0; a < 4u; a++) ru[a] = rl < n1 ? U[(unsigned long)(t1 + rl) * wrs + h * 128u + col + a] : 0.0f;
#pragma unroll
      for (u32 k = 0; k < 4u; k++) rm[k] = Mb[(((unsigned long)(b + 1u) * nv + h) * GC) * GC + th + NT * k];
      rg = th < n1 ? Gc[(unsigned long)(t1 + th) * nv + h] : 0.0f;
    }
    /* Delta = U - W S0, row rl of the block (0 for rows >= n) */
    float p[4], d[4];
    sq_prod(sq_w, st, l, p);
#pragma unroll
    for (u32 a = 0; a < 4u; a++) d[a] = rl < n ? u[a] - p[a] : 0.0f;
    *(LDSP f4 *)&sq_d[w][rl][0] = (f4){d[0], d[1], d[2], d[3]}; /* this wave's rows of Delta */
    /* O = diag(gamma) Q S0 + M Delta (M is 0 above the diagonal) */
    sq_prod(sq_q, st, l, p);
    const float gl = sq_G[rl];
    float o[4];
#pragma unroll
    for (u32 a = 0; a < 4u; a++) o[a] = __builtin_expf(gl) * p[a];
#pragma unroll 8
    for (u32 s2 = 0; s2 < GC; s2++) {
      const float mm = sq_m[rl][s2];
      const f4 dv = *(const LDSP f4 *)&sq_d[w][s2][0];
      o[0] += mm * dv.x, o[1] += mm * dv.y, o[2] += mm * dv.z, o[3] += mm * dv.w;
    }
    if (rl < n) {
      G float *op = out + (t0 + rl) * os + h * 128u + col;
#pragma unroll
      for (u32 a = 0; a < 4u; a++) op[a] = o[a];
    }
    /* S_new = gamma_n S0 + K^T diag(gamma_n / gamma) Delta */
    const float Gn = sq_G[n - 1u], eg = __builtin_expf(Gn), sc = __builtin_expf(Gn - gl);
    /* the reads of sq_d above are done (one wave: LDS operations in order) */
    *(LDSP f4 *)&sq_d[w][rl][0] = (f4){d[0] * sc, d[1] * sc, d[2] * sc, d[3] * sc};
#pragma unroll
    for (u32 i = 0; i < 16u; i++) st[i] *= eg;
#pragma unroll 4
    for (u32 r = 0; r < GC; r++) {
      const f4 kv = *(const LDSP f4 *)&sq_k[r][4u * l];
      const f4 dv = *(const LDSP f4 *)&sq_d[w][r][0];
      const float kk[4] = {kv.x, kv.y, kv.z, kv.w}, dd[4] = {dv.x, dv.y, dv.z, dv.w};
#pragma unroll
      for (u32 k = 0; k < 4u; k++)
#pragma unroll
        for (u32 a = 0; a < 4u; a++) st[4u * k + a] += kk[k] * dd[a];
    }
    lbarrier(); /* the LDS of this block is read before the next block writes it */
  }
  G float *Sw = S + ((c + T - 1u) % ns) * slot + own;
#pragma unroll
  for (u32 k = 0; k < 4u; k++)
#pragma unroll
    for (u32 a = 0; a < 4u; a++) Sw[k * 128u + a] = st[4u * k + a];
}

/* The conv inputs of the last 3 of T tokens (positions pos + T - 3 ..) into
 * the ring, after an ie_gdn launch with rw = 0 (a prompt chunk: more tokens
 * than the ring has slots, so ie_gdn cannot write the ring safely while
 * other workgroups still read it). Thread i: channel i % cd of token T - 3
 * + i / cd. */
KERNEL ie_ring_store(const G float *in, G float *ring, u32 pos, u32 T, u32 cd, u32 is) {
  const u32 i = wgid() * NT + tid(), n = T < 3u ? T : 3u;
  if (i >= n * cd) return;
  const u32 t = T - n + i / cd, c = i % cd;
  ring[((pos + t) & (GDN_RING - 1u)) * cd + c] = in[t * is + c];
}

/* Attention of a prompt chunk in one launch: workgroup (h, y) = query head h
 * of token y (position pos0 + y), all positions 0 .. pos0 + y; wave w does
 * the positions w, w + 8, .. with an online softmax, then the 8 waves merge
 * in LDS (as ie_attn_split, with one split). Output gate and Q8 copy as
 * ie_attn_split. Strides (bytes) between the tokens: qs (q), os (out), oqs
 * (oq), gs (gate). hd <= 256, hd % 32 == 0 when oq is set. */
KERNEL ie_attn_pf(const G float *q, const G kvt *kc, const G kvt *vc, G float *out, u32 pos0, u32 hd, u32 n_head,
                  u32 n_kv, G u8 *oq, const G float *gate, u32 gstride, u32 qs, u32 os, u32 oqs, u32 gs) {
  q = TOKC(q, qs), out = TOK(out, os), oq = TOK(oq, oqs), gate = TOK(gate, gs);
  const u32 h = wgid(), pos = pos0 + tokid(), kh = h / (n_head / n_kv), kvd = n_kv * hd;
  const u32 w = tid() >> 5, l = lane();
  const float scale = 1.0f / __builtin_sqrtf((float)hd);
  float qv[8], acc[8];
  for (u32 j = 0; j < 8u; j++) {
    const u32 i = l + 32u * j;
    qv[j] = i < hd ? q[h * hd + i] : 0.0f;
    acc[j] = 0.0f;
  }
  float m = -__builtin_inff(), sum = 0.0f;
  for (u32 p = w; p <= pos; p += 8u) {
    kvrow_t k = KVROWP(kc, p, kh);
    kvrow_t v = KVROWP(vc, p, kh);
    float d = 0.0f;
    for (u32 j = 0; j < 8u; j++)
      if (l + 32u * j < hd) d += qv[j] * KVAT(k, l + 32u * j);
    d = wave_sum_all(d) * scale;
    const float mn = __builtin_fmaxf(m, d), c = __builtin_expf(m - mn), e = __builtin_expf(d - mn);
    sum = sum * c + e;
    for (u32 j = 0; j < 8u; j++)
      if (l + 32u * j < hd) acc[j] = acc[j] * c + e * KVAT(v, l + 32u * j);
    m = mn;
  }
  if (l == 0u) at_m[w] = m, at_l[w] = sum;
  for (u32 j = 0; j < 8u; j++)
    if (l + 32u * j < hd) at_o[w][l + 32u * j] = acc[j];
  barrier();
  float M = at_m[0];
  for (u32 x = 1; x < 8u; x++) M = __builtin_fmaxf(M, at_m[x]);
  float L = 0.0f;
  for (u32 x = 0; x < 8u; x++) L += at_l[x] * (at_m[x] == -__builtin_inff() ? 0.0f : __builtin_expf(at_m[x] - M));
  if (tid() < hd) { /* whole waves when oq is set */
    float o = 0.0f;
    for (u32 x = 0; x < 8u; x++)
      if (at_m[x] != -__builtin_inff()) o += at_o[x][tid()] * __builtin_expf(at_m[x] - M);
    o = o / L;
    if (gate) o = o * sigmoidf(gate[h * gstride + tid()]);
#ifdef IE_MEGA
    out[h * hd + tid()] = o;
#else
    if (out) out[h * hd + tid()] = o;
#endif
    if (oq) quant_wave(o, (h * hd + tid()) >> 5, oq, (n_head * hd) >> 5);
  }
}

/* RMSNorm of many tokens (prompt chunks): workgroup y = token y does the
 * whole row (each element read once for the sum of squares, once for the
 * output), wave w the blocks w, w + 8, .. . Same arithmetic as rmsnorm_wg. */
KERNEL ie_rmsnorm_t(const G float *x, const G float *w, G float *y, u32 n, float eps, G u8 *q, u32 xs, u32 ys, u32 qs) {
  x = TOKC(x, xs), y = TOK(y, ys), q = TOK(q, qs);
  rmsnorm_wg(x, w, y, n, eps, q);
}

/* Attention of a prompt chunk, grouped: workgroup (g, y) = KV head g of
 * token y (position pos0 + y) and its GA = n_head / n_kv query heads (<= 8).
 * Each K and V row is read once for all GA heads (6 for Qwen3.8-27B), and
 * the GA dot products are independent (more work in flight per wave). Wave
 * w does the positions w, w + 8, ..; then the waves merge one head at a
 * time in LDS. As ie_attn_pf otherwise. */
#define GA_MAX 8u
static LDS float ag_m[8][GA_MAX], ag_l[8][GA_MAX];
KERNEL ie_attn_pfg(const G float *q, const G kvt *kc, const G kvt *vc, G float *out, u32 pos0, u32 hd, u32 n_head,
                   u32 n_kv, G u8 *oq, const G float *gate, u32 gstride, u32 qs, u32 os, u32 oqs, u32 gs) {
  q = TOKC(q, qs), out = TOK(out, os), oq = TOK(oq, oqs), gate = TOK(gate, gs);
  const u32 kh = wgid(), pos = pos0 + tokid(), ga = n_head / n_kv, kvd = n_kv * hd;
  const u32 w = tid() >> 5, l = lane();
  const float scale = 1.0f / __builtin_sqrtf((float)hd);
  float qv[GA_MAX][8], acc[GA_MAX][8], m[GA_MAX], sum[GA_MAX];
#pragma unroll
  for (u32 g = 0; g < GA_MAX; g++) {
    m[g] = -__builtin_inff(), sum[g] = 0.0f;
    for (u32 j = 0; j < 8u; j++) {
      const u32 i = l + 32u * j;
      qv[g][j] = g < ga && i < hd ? q[(kh * ga + g) * hd + i] : 0.0f;
      acc[g][j] = 0.0f;
    }
  }
  for (u32 p = w; p <= pos; p += 8u) {
    kvrow_t k = KVROWP(kc, p, kh);
    kvrow_t v = KVROWP(vc, p, kh);
    float kr[8], vr[8];
    for (u32 j = 0; j < 8u; j++) {
      kr[j] = l + 32u * j < hd ? KVAT(k, l + 32u * j) : 0.0f;
      vr[j] = l + 32u * j < hd ? KVAT(v, l + 32u * j) : 0.0f;
    }
#pragma unroll
    for (u32 g = 0; g < GA_MAX; g++) {
      if (g < ga) { /* uniform */
      float d = 0.0f;
      for (u32 j = 0; j < 8u; j++) d += qv[g][j] * kr[j];
      d = wave_sum_all(d) * scale;
      const float mn = __builtin_fmaxf(m[g], d), c = __builtin_expf(m[g] - mn), e = __builtin_expf(d - mn);
      sum[g] = sum[g] * c + e;
      for (u32 j = 0; j < 8u; j++) acc[g][j] = acc[g][j] * c + e * vr[j];
      m[g] = mn;
      }
    }
  }
  if (l == 0u) {
#pragma unroll
    for (u32 g = 0; g < GA_MAX; g++) ag_m[w][g] = m[g], ag_l[w][g] = sum[g];
  }
#pragma unroll
  for (u32 g = 0; g < GA_MAX; g++) {
    if (g >= ga) continue; /* uniform */
    for (u32 j = 0; j < 8u; j++)
      if (l + 32u * j < hd) at_o[w][l + 32u * j] = acc[g][j];
    barrier();
    float M = ag_m[0][g];
    for (u32 x = 1; x < 8u; x++) M = __builtin_fmaxf(M, ag_m[x][g]);
    float L = 0.0f;
    for (u32 x = 0; x < 8u; x++) L += ag_m[x][g] == -__builtin_inff() ? 0.0f : ag_l[x][g] * __builtin_expf(ag_m[x][g] - M);
    if (tid() < hd) {
      float o = 0.0f;
      for (u32 x = 0; x < 8u; x++)
        if (ag_m[x][g] != -__builtin_inff()) o += at_o[x][tid()] * __builtin_expf(ag_m[x][g] - M);
      o = o / L;
      const u32 h = kh * ga + g;
      if (gate) o = o * sigmoidf(gate[h * gstride + tid()]);
#ifdef IE_MEGA
      out[h * hd + tid()] = o;
#else
      if (out) out[h * hd + tid()] = o;
#endif
      if (oq) quant_wave(o, (h * hd + tid()) >> 5, oq, (n_head * hd) >> 5);
    }
    barrier(); /* at_o is read before the next head writes it */
  }
}

/* Attention of a prompt chunk with fp16 WMMA (flash attention): workgroup
 * (kh, part, tile) = KV head kh, output columns FA_DC part .. + FA_DC - 1
 * of each head, and the 16 tokens 16 tile .. + 15 of the chunk (positions
 * pos0 + t). Wave w < GA = n_head / n_kv (<= 8) does query head kh * GA + w
 * for those 16 tokens; all waves load. Per block of FA_NB = 32 key
 * positions: K (fp16, key rows, all of hd) and the part's columns of V
 * (fp16, transposed: one row per column) go to LDS once for the GA heads and
 * 16 tokens; then
 *   S = (Q * scale) K^T     16 x 32, two WMMA tiles, K-dim = hd (fp16 x fp16 -> f32)
 *   online softmax per token row in f32 (causal mask: key > token position -> -inf)
 *   O = O * c + P V         16 x FA_DC, P as fp16 through LDS (D layout -> A layout)
 * The output is split in parts so that a wave holds Q (64 registers) and
 * its part of O (64): S is computed once per part. WMMA lane layout (gfx12,
 * tools/wmma_test.c): A lane l = row l % 16, K 8 (l / 16) .. + 7; B (given
 * as N x K) lane l = column l % 16, the same K; D lane l, element v = row
 * 8 (l / 16) + v, column l % 16. The row sums stay per lane until the end
 * (c is the same in every lane of a row). Not bitwise equal to ie_attn_pfg:
 * Q, K, V and P are rounded to fp16 (relative error <= 2^-11 each), the sums
 * are f32 in another order. hd % 32 == 0, hd <= 256. Output and its fused Q8
 * copy as ie_attn_pfg (the Q8 copy by the workgroup of the last part). */
#define FA_NB 32u
#define FA_DC 128u
#ifndef FA_KPAD
#define FA_KPAD 8u
#endif
#ifndef FA_PPAD
#define FA_PPAD 8u
#endif
#ifndef FA2_VPAD
#define FA2_VPAD 8u
#endif
#define FA_KS (256u + FA_KPAD) /* LDS row stride of K, halves */
#define FA_VS (FA_NB + FA_PPAD) /* LDS row stride of V^T and of P, halves */
static LDS f16 fa_k[FA_NB * FA_KS];
static LDS f16 fa_vt[FA_DC * FA_VS];
static LDS f16 fa_p[8u][16u * FA_VS];
#if defined(__GFX11__)
/* gfx11: the same body on the native WMMA layouts. K, V^T and P are read from LDS as gfx11 operands (lane l: row
 * l % 16 with all 16 K elements), S and O stay in the gfx11 C/D layout (element v: row 2 v + l / 16), and only Q, held
 * in the gfx12 A layout (half the registers), is widened once per k-step for both S tiles (iwc_ab4). The products and
 * their K order are those of the gfx12 body through ie_wmma_compat.h, so the results are bitwise the same. */
static inline __attribute__((always_inline)) iwc_h16 fa11_ld(const LDSP f16 *p) { /* 16 halves, 16-byte aligned */
  const h8 a = *(const LDSP h8 *)p, b = *(const LDSP h8 *)(p + 8);
  return __builtin_shufflevector(a, b, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
}
static inline __attribute__((always_inline)) void attn_fa_body(const G float *q, const G kvt *kc, const G kvt *vc, G float *out,
                                                              u32 pos0, u32 hd, u32 n_head, u32 n_kv, const G float *gate,
                                                              u32 gstride, u32 qs, u32 os, u32 gs, u32 T, const int sw, u32 win,
                                                              u32 len, const G float *sinks) {
  const u32 ga = n_head / n_kv, ngroups = (ga + 7u) / 8u; /* 8 waves: heads 8 gsub .. 8 gsub + 7 */
  const u32 ntile = (T + 15u) / 16u, nparts = (hd + FA_DC - 1u) / FA_DC;
  const u32 tile = wgid() % ntile, part = (wgid() / ntile) % nparts;
  const u32 gsub = (wgid() / (ntile * nparts)) % ngroups, kh = wgid() / (ntile * nparts * ngroups), t0 = 16u * tile;
  const u32 kvd = n_kv * hd, w = tid() >> 5, l = lane(), hl = l >> 4, rl = l & 15u;
  const u32 nks = hd / 16u, h = kh * ga + 8u * gsub + w, c0 = part * FA_DC, nc = hd - c0 < FA_DC ? hd - c0 : FA_DC;
  const int on = 8u * gsub + w < ga; /* wave-uniform */
  const u32 tlast = t0 + 15u < T ? t0 + 15u : T - 1u, kend = pos0 + tlast + 1u; /* keys 0 .. kend - 1 */
  const float scale = 1.0f / __builtin_sqrtf((float)hd);
  /* Q (scaled, fp16) in the A layout: token t0 + rl, elements 16 ks + 8 hl .. + 7 */
  h8 qa[16];
  {
    const u32 tq = t0 + rl < T ? t0 + rl : T - 1u;
    const G float *qr = (const G float *)((const G u8 *)q + (unsigned long)tq * qs) + h * hd;
#pragma unroll
    for (u32 ks = 0; ks < 16u; ks++)
      for (u32 e = 0; e < 8u; e++) qa[ks][e] = on && ks < nks ? (f16)(qr[16u * ks + 8u * hl + e] * scale) : (f16)0.0f;
  }
  v8f o[FA_DC / 16u], zero = (v8f)(0.0f);
  float m[8], ls[8];
#pragma unroll
  for (u32 nt = 0; nt < FA_DC / 16u; nt++) o[nt] = zero;
  for (u32 v = 0; v < 8u; v++) m[v] = -__builtin_inff(), ls[v] = 0.0f;
  const u32 h4 = hd >> 2, n4 = FA_NB * h4, c4 = nc >> 2; /* float4 per key row, per block; of the part */
  /* sw (flint): a window of win keys (win 0: all), key p in row p % len, sinks */
  const u32 kbeg = sw && win && pos0 + t0 + 1u > win ? pos0 + t0 + 1u - win : 0u;
  for (u32 kb = kbeg; kb < kend; kb += FA_NB) {
    /* K (all of hd) and V (the part's columns) of keys kb .. kb + 31 to LDS (fp16); keys >= kend as zeros */
    for (u32 i4 = tid(); i4 < n4; i4 += NT) {
      const u32 r = i4 / h4, e4 = i4 - r * h4, p = kb + r;
      f32x4 kv = (f32x4){0.0f, 0.0f, 0.0f, 0.0f};
      if (p < kend) kv = KVLD4(kc, sw ? p % len : p, kh, e4);
      LDSP f16 *kd = fa_k + r * FA_KS + 4u * e4;
      kd[0] = (f16)kv.x, kd[1] = (f16)kv.y, kd[2] = (f16)kv.z, kd[3] = (f16)kv.w;
    }
    for (u32 i4 = tid(); i4 < FA_NB * c4; i4 += NT) {
      const u32 r = i4 / c4, e4 = i4 - r * c4, p = kb + r;
      f32x4 vv = (f32x4){0.0f, 0.0f, 0.0f, 0.0f};
      if (p < kend) vv = KVLD4O(vc, sw ? p % len : p, kh, c0, e4);
      fa_vt[(4u * e4 + 0u) * FA_VS + r] = (f16)vv.x;
      fa_vt[(4u * e4 + 1u) * FA_VS + r] = (f16)vv.y;
      fa_vt[(4u * e4 + 2u) * FA_VS + r] = (f16)vv.z;
      fa_vt[(4u * e4 + 3u) * FA_VS + r] = (f16)vv.w;
    }
    barrier();
    if (on) {
      /* S = Q K^T: two 16 x 16 tiles (keys kb + 16 j + rl) */
      v8f s[2] = {zero, zero};
#pragma unroll
      for (u32 ks = 0; ks < 16u; ks++)
        if (ks < nks) {
          const iwc_h16 qk = __builtin_bit_cast(iwc_h16, iwc_ab4(__builtin_bit_cast(iwc_u4, qa[ks])));
#pragma unroll
          for (u32 j = 0; j < 2u; j++)
            s[j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(qk, fa11_ld(fa_k + (16u * j + rl) * FA_KS + 16u * ks), s[j]);
        }
      /* online softmax of rows 2 v + hl (tokens t0 + 2 v + hl) */
      float c[8];
#pragma unroll
      for (u32 v = 0; v < 8u; v++) {
        const u32 tp = pos0 + t0 + 2u * v + hl; /* this row's position */
        const u32 k0 = kb + rl, k1 = kb + 16u + rl;
        const int v0 = k0 <= tp && (!sw || !win || k0 + win > tp), v1 = k1 <= tp && (!sw || !win || k1 + win > tp);
        const float s0 = v0 ? s[0][v] : -__builtin_inff(), s1 = v1 ? s[1][v] : -__builtin_inff();
        float rm = __builtin_fmaxf(s0, s1);
        for (u32 x = 1u; x < 16u; x <<= 1) rm = __builtin_fmaxf(rm, shfl_xor_f(rm, x)); /* the 16 lanes of the row */
        const float mn = __builtin_fmaxf(m[v], rm);
        /* sw: a row may have no key yet (its window starts later): then 0, not exp(-inf + inf) */
        const float mz = sw && mn == -__builtin_inff() ? 0.0f : mn;
        c[v] = __builtin_expf(m[v] - mz);
        const float p0 = __builtin_expf(s0 - mz), p1 = __builtin_expf(s1 - mz);
        ls[v] = ls[v] * c[v] + p0 + p1;
        m[v] = mn;
        LDSP f16 *pr = fa_p[w] + (2u * v + hl) * FA_VS;
        pr[rl] = (f16)p0;
        pr[16u + rl] = (f16)p1;
      }
      __asm__ volatile(IE_ASM_WAIT_DS ::: "memory"); /* this wave's P stores before its loads */
      iwc_h16 pa[2];
      for (u32 kk = 0; kk < 2u; kk++) pa[kk] = fa11_ld(fa_p[w] + rl * FA_VS + 16u * kk);
#pragma unroll
      for (u32 nt = 0; nt < FA_DC / 16u; nt++) {
        if (16u * nt >= nc) continue;
        for (u32 v = 0; v < 8u; v++) o[nt][v] *= c[v];
#pragma unroll
        for (u32 kk = 0; kk < 2u; kk++) {
          o[nt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(pa[kk], fa11_ld(fa_vt + (16u * nt + rl) * FA_VS + 16u * kk), o[nt]);
        }
      }
    }
    barrier();
  }
  if (on) {
    float inv[8];
    for (u32 v = 0; v < 8u; v++) {
      float x = ls[v];
      for (u32 s = 1u; s < 16u; s <<= 1) x += shfl_xor_f(x, s);
      if (sw && sinks) x += __builtin_expf(sinks[h] - m[v]); /* the sink: in the denominator only */
      inv[v] = 1.0f / x;
    }
#pragma unroll
    for (u32 nt = 0; nt < FA_DC / 16u; nt++) {
      if (16u * nt >= nc) continue;
      for (u32 v = 0; v < 8u; v++) {
        const u32 tk = t0 + 2u * v + hl, d = c0 + 16u * nt + rl;
        if (tk >= T) continue;
        float x = o[nt][v] * inv[v];
        if (gate) x = x * sigmoidf(((const G float *)((const G u8 *)gate + (unsigned long)tk * gs))[h * gstride + d]);
        ((G float *)((G u8 *)out + (unsigned long)tk * os))[h * hd + d] = x;
      }
    }
  }
}
#else
static inline __attribute__((always_inline)) void attn_fa_body(const G float *q, const G kvt *kc, const G kvt *vc, G float *out,
                                                              u32 pos0, u32 hd, u32 n_head, u32 n_kv, const G float *gate,
                                                              u32 gstride, u32 qs, u32 os, u32 gs, u32 T, const int sw, u32 win,
                                                              u32 len, const G float *sinks) {
  const u32 ga = n_head / n_kv, ngroups = (ga + 7u) / 8u; /* 8 waves: heads 8 gsub .. 8 gsub + 7 */
  const u32 ntile = (T + 15u) / 16u, nparts = (hd + FA_DC - 1u) / FA_DC;
  const u32 tile = wgid() % ntile, part = (wgid() / ntile) % nparts;
  const u32 gsub = (wgid() / (ntile * nparts)) % ngroups, kh = wgid() / (ntile * nparts * ngroups), t0 = 16u * tile;
  const u32 kvd = n_kv * hd, w = tid() >> 5, l = lane(), hl = l >> 4, rl = l & 15u;
  const u32 nks = hd / 16u, h = kh * ga + 8u * gsub + w, c0 = part * FA_DC, nc = hd - c0 < FA_DC ? hd - c0 : FA_DC;
  const int on = 8u * gsub + w < ga; /* wave-uniform */
  const u32 tlast = t0 + 15u < T ? t0 + 15u : T - 1u, kend = pos0 + tlast + 1u; /* keys 0 .. kend - 1 */
  const float scale = 1.0f / __builtin_sqrtf((float)hd);
  /* Q (scaled, fp16) in the A layout: token t0 + rl, elements 16 ks + 8 hl .. + 7 */
  h8 qa[16];
  {
    const u32 tq = t0 + rl < T ? t0 + rl : T - 1u;
    const G float *qr = (const G float *)((const G u8 *)q + (unsigned long)tq * qs) + h * hd;
#pragma unroll
    for (u32 ks = 0; ks < 16u; ks++)
      for (u32 e = 0; e < 8u; e++) qa[ks][e] = on && ks < nks ? (f16)(qr[16u * ks + 8u * hl + e] * scale) : (f16)0.0f;
  }
  v8f o[FA_DC / 16u], zero = (v8f)(0.0f);
  float m[8], ls[8];
#pragma unroll
  for (u32 nt = 0; nt < FA_DC / 16u; nt++) o[nt] = zero;
  for (u32 v = 0; v < 8u; v++) m[v] = -__builtin_inff(), ls[v] = 0.0f;
  const u32 h4 = hd >> 2, n4 = FA_NB * h4, c4 = nc >> 2; /* float4 per key row, per block; of the part */
  /* sw (flint): a window of win keys (win 0: all), key p in row p % len, sinks */
  const u32 kbeg = sw && win && pos0 + t0 + 1u > win ? pos0 + t0 + 1u - win : 0u;
  for (u32 kb = kbeg; kb < kend; kb += FA_NB) {
    /* K (all of hd) and V (the part's columns) of keys kb .. kb + 31 to LDS (fp16); keys >= kend as zeros */
    for (u32 i4 = tid(); i4 < n4; i4 += NT) {
      const u32 r = i4 / h4, e4 = i4 - r * h4, p = kb + r;
      f32x4 kv = (f32x4){0.0f, 0.0f, 0.0f, 0.0f};
      if (p < kend) kv = KVLD4(kc, sw ? p % len : p, kh, e4);
      LDSP f16 *kd = fa_k + r * FA_KS + 4u * e4;
      kd[0] = (f16)kv.x, kd[1] = (f16)kv.y, kd[2] = (f16)kv.z, kd[3] = (f16)kv.w;
    }
    for (u32 i4 = tid(); i4 < FA_NB * c4; i4 += NT) {
      const u32 r = i4 / c4, e4 = i4 - r * c4, p = kb + r;
      f32x4 vv = (f32x4){0.0f, 0.0f, 0.0f, 0.0f};
      if (p < kend) vv = KVLD4O(vc, sw ? p % len : p, kh, c0, e4);
      fa_vt[(4u * e4 + 0u) * FA_VS + r] = (f16)vv.x;
      fa_vt[(4u * e4 + 1u) * FA_VS + r] = (f16)vv.y;
      fa_vt[(4u * e4 + 2u) * FA_VS + r] = (f16)vv.z;
      fa_vt[(4u * e4 + 3u) * FA_VS + r] = (f16)vv.w;
    }
    barrier();
    if (on) {
      /* S = Q K^T: two 16 x 16 tiles (keys kb + 16 j + rl) */
      v8f s[2];
#pragma unroll
      for (u32 j = 0; j < 2u; j++) {
        s[j] = zero;
#pragma unroll
        for (u32 ks = 0; ks < 16u; ks++)
          if (ks < nks) {
            const h8 kb8 = *(const LDSP h8 *)(fa_k + (16u * j + rl) * FA_KS + 16u * ks + 8u * hl);
            s[j] = IE_WMMA_F16(qa[ks], kb8, s[j]);
          }
      }
      /* online softmax of rows 8 hl + v (tokens t0 + 8 hl + v) */
      float c[8];
#pragma unroll
      for (u32 v = 0; v < 8u; v++) {
        const u32 tp = pos0 + t0 + 8u * hl + v; /* this row's position */
        const u32 k0 = kb + rl, k1 = kb + 16u + rl;
        const int v0 = k0 <= tp && (!sw || !win || k0 + win > tp), v1 = k1 <= tp && (!sw || !win || k1 + win > tp);
        const float s0 = v0 ? s[0][v] : -__builtin_inff(), s1 = v1 ? s[1][v] : -__builtin_inff();
        float rm = __builtin_fmaxf(s0, s1);
        for (u32 x = 1u; x < 16u; x <<= 1) rm = __builtin_fmaxf(rm, shfl_xor_f(rm, x)); /* the 16 lanes of the row */
        const float mn = __builtin_fmaxf(m[v], rm);
        /* sw: a row may have no key yet (its window starts later): then 0, not exp(-inf + inf) */
        const float mz = sw && mn == -__builtin_inff() ? 0.0f : mn;
        c[v] = __builtin_expf(m[v] - mz);
        const float p0 = __builtin_expf(s0 - mz), p1 = __builtin_expf(s1 - mz);
        ls[v] = ls[v] * c[v] + p0 + p1;
        m[v] = mn;
        LDSP f16 *pr = fa_p[w] + (8u * hl + v) * FA_VS;
        pr[rl] = (f16)p0;
        pr[16u + rl] = (f16)p1;
      }
      __asm__ volatile(IE_ASM_WAIT_DS ::: "memory"); /* this wave's P stores before its loads */
      h8 pa[2];
      for (u32 kk = 0; kk < 2u; kk++) pa[kk] = *(const LDSP h8 *)(fa_p[w] + rl * FA_VS + 16u * kk + 8u * hl);
#pragma unroll
      for (u32 nt = 0; nt < FA_DC / 16u; nt++) {
        if (16u * nt >= nc) continue;
        for (u32 v = 0; v < 8u; v++) o[nt][v] *= c[v];
#pragma unroll
        for (u32 kk = 0; kk < 2u; kk++) {
          const h8 vb = *(const LDSP h8 *)(fa_vt + (16u * nt + rl) * FA_VS + 16u * kk + 8u * hl);
          o[nt] = IE_WMMA_F16(pa[kk], vb, o[nt]);
        }
      }
    }
    barrier();
  }
  if (on) {
    float inv[8];
    for (u32 v = 0; v < 8u; v++) {
      float x = ls[v];
      for (u32 s = 1u; s < 16u; s <<= 1) x += shfl_xor_f(x, s);
      if (sw && sinks) x += __builtin_expf(sinks[h] - m[v]); /* the sink: in the denominator only */
      inv[v] = 1.0f / x;
    }
#pragma unroll
    for (u32 nt = 0; nt < FA_DC / 16u; nt++) {
      if (16u * nt >= nc) continue;
      for (u32 v = 0; v < 8u; v++) {
        const u32 tk = t0 + 8u * hl + v, d = c0 + 16u * nt + rl;
        if (tk >= T) continue;
        float x = o[nt][v] * inv[v];
        if (gate) x = x * sigmoidf(((const G float *)((const G u8 *)gate + (unsigned long)tk * gs))[h * gstride + d]);
        ((G float *)((G u8 *)out + (unsigned long)tk * os))[h * hd + d] = x;
      }
    }
  }
}
#endif /* __GFX11__ */
KERNEL ie_attn_fa(const G float *q, const G kvt *kc, const G kvt *vc, G float *out, u32 pos0, u32 hd, u32 n_head,
                  u32 n_kv, const G float *gate, u32 gstride, u32 qs, u32 os, u32 gs, u32 T) {
  attn_fa_body(q, kc, vc, out, pos0, hd, n_head, n_kv, gate, gstride, qs, os, gs, T, 0, 0u, 1u, 0);
}

#if defined(__GFX11__)
/* ie_attn_fa_fast: gfx11 flash attention with direct f16 K/V LDS staging, hardware exp2f, full-causal fast path,
 * and lbarrier(). Same grid and arguments as ie_attn_fa. */
KERNEL ie_attn_fa_fast(const G float *q, const G kvt *kc, const G kvt *vc, G float *out, u32 pos0, u32 hd, u32 n_head,
                       u32 n_kv, const G float *gate, u32 gstride, u32 qs, u32 os, u32 gs, u32 T) {
  const u32 ga = n_head / n_kv, ngroups = (ga + 7u) / 8u;
  const u32 ntile = (T + 15u) / 16u, nparts = (hd + FA_DC - 1u) / FA_DC;
  const u32 tile = wgid() % ntile, part = (wgid() / ntile) % nparts;
  const u32 gsub = (wgid() / (ntile * nparts)) % ngroups, kh = wgid() / (ntile * nparts * ngroups), t0 = 16u * tile;
  const u32 kvd = n_kv * hd, w = tid() >> 5, l = lane(), hl = l >> 4, rl = l & 15u;
  const u32 nks = hd / 16u, h = kh * ga + 8u * gsub + w, c0 = part * FA_DC, nc = hd - c0 < FA_DC ? hd - c0 : FA_DC;
  const int on = 8u * gsub + w < ga;
  const u32 tlast = t0 + 15u < T ? t0 + 15u : T - 1u, kend = pos0 + tlast + 1u;
  const float scale = 1.4426950408889634f / __builtin_sqrtf((float)hd); /* log2(e) / sqrt(hd) for hardware exp2f */
  h8 qa[16];
  {
    const u32 tq = t0 + rl < T ? t0 + rl : T - 1u;
    const G float *qr = (const G float *)((const G u8 *)q + (unsigned long)tq * qs) + h * hd;
#pragma unroll
    for (u32 ks = 0; ks < 16u; ks++)
      for (u32 e = 0; e < 8u; e++) qa[ks][e] = on && ks < nks ? (f16)(qr[16u * ks + 8u * hl + e] * scale) : (f16)0.0f;
  }
  v8f o[FA_DC / 16u], zero = (v8f)(0.0f);
  float m[8], ls[8];
#pragma unroll
  for (u32 nt = 0; nt < FA_DC / 16u; nt++) o[nt] = zero;
  for (u32 v = 0; v < 8u; v++) m[v] = -__builtin_inff(), ls[v] = 0.0f;
  const u32 h4 = hd >> 2, c4 = nc >> 2;
  const u32 h8 = hd >> 3, n8 = FA_NB * h8;
  for (u32 kb = 0u; kb < kend; kb += FA_NB) {
    const int full = kb + FA_NB - 1u <= pos0 + t0;
#if !defined(IE_KV_Q4) && !defined(IE_KV_Q8) && !defined(IE_KV_F32)
    /* Direct FP16 K (16-byte u32x4) and V (8-byte h4) loads into LDS without f16<->f32 round-trip */
    for (u32 i8 = tid(); i8 < n8; i8 += NT) {
      const u32 r = i8 / h8, e8 = i8 - r * h8, p = kb + r;
      const u32x4 kv = (full || p < kend)
                           ? *(const G u32x4 *)(kc + (unsigned long)p * kvd + kh * hd + 8u * e8)
                           : (u32x4)(0u);
      *(LDSP u32x4 *)(fa_k + r * FA_KS + 8u * e8) = kv;
    }
    for (u32 i4 = tid(); i4 < FA_NB * c4; i4 += NT) {
      const u32 r = i4 / c4, e4 = i4 - r * c4, p = kb + r;
      typedef f16 fa_h4 __attribute__((ext_vector_type(4)));
      const fa_h4 vv = (full || p < kend)
                           ? *(const G fa_h4 *)(vc + (unsigned long)p * kvd + kh * hd + c0 + 4u * e4)
                           : (fa_h4){(f16)0.0f, (f16)0.0f, (f16)0.0f, (f16)0.0f};
      fa_vt[(4u * e4 + 0u) * FA_VS + r] = vv.x;
      fa_vt[(4u * e4 + 1u) * FA_VS + r] = vv.y;
      fa_vt[(4u * e4 + 2u) * FA_VS + r] = vv.z;
      fa_vt[(4u * e4 + 3u) * FA_VS + r] = vv.w;
    }
#else
    for (u32 i4 = tid(); i4 < FA_NB * h4; i4 += NT) {
      const u32 r = i4 / h4, e4 = i4 - r * h4, p = kb + r;
      f32x4 kv = (f32x4){0.0f, 0.0f, 0.0f, 0.0f};
      if (full || p < kend) kv = KVLD4(kc, p, kh, e4);
      LDSP f16 *kd = fa_k + r * FA_KS + 4u * e4;
      kd[0] = (f16)kv.x, kd[1] = (f16)kv.y, kd[2] = (f16)kv.z, kd[3] = (f16)kv.w;
    }
    for (u32 i4 = tid(); i4 < FA_NB * c4; i4 += NT) {
      const u32 r = i4 / c4, e4 = i4 - r * c4, p = kb + r;
      f32x4 vv = (f32x4){0.0f, 0.0f, 0.0f, 0.0f};
      if (full || p < kend) vv = KVLD4O(vc, p, kh, c0, e4);
      fa_vt[(4u * e4 + 0u) * FA_VS + r] = (f16)vv.x;
      fa_vt[(4u * e4 + 1u) * FA_VS + r] = (f16)vv.y;
      fa_vt[(4u * e4 + 2u) * FA_VS + r] = (f16)vv.z;
      fa_vt[(4u * e4 + 3u) * FA_VS + r] = (f16)vv.w;
    }
#endif
    lbarrier();
    if (on) {
      v8f s[2] = {zero, zero};
#pragma unroll
      for (u32 ks = 0; ks < 16u; ks++)
        if (ks < nks) {
          const iwc_h16 qk = __builtin_bit_cast(iwc_h16, iwc_ab4(__builtin_bit_cast(iwc_u4, qa[ks])));
#pragma unroll
          for (u32 j = 0; j < 2u; j++)
            s[j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(qk, fa11_ld(fa_k + (16u * j + rl) * FA_KS + 16u * ks), s[j]);
        }
      float c[8];
      if (full) {
#pragma unroll
        for (u32 v = 0; v < 8u; v++) {
          const float s0 = s[0][v], s1 = s[1][v];
          float rm = __builtin_fmaxf(s0, s1);
          for (u32 x = 1u; x < 16u; x <<= 1) rm = __builtin_fmaxf(rm, shfl_xor_f(rm, x));
          const float mn = __builtin_fmaxf(m[v], rm);
          c[v] = __builtin_exp2f(m[v] - mn);
          const float p0 = __builtin_exp2f(s0 - mn), p1 = __builtin_exp2f(s1 - mn);
          ls[v] = ls[v] * c[v] + p0 + p1;
          m[v] = mn;
          LDSP f16 *pr = fa_p[w] + (2u * v + hl) * FA_VS;
          pr[rl] = (f16)p0;
          pr[16u + rl] = (f16)p1;
        }
      } else {
#pragma unroll
        for (u32 v = 0; v < 8u; v++) {
          const u32 tp = pos0 + t0 + 2u * v + hl;
          const u32 k0 = kb + rl, k1 = kb + 16u + rl;
          const float s0 = k0 <= tp ? s[0][v] : -__builtin_inff();
          const float s1 = k1 <= tp ? s[1][v] : -__builtin_inff();
          float rm = __builtin_fmaxf(s0, s1);
          for (u32 x = 1u; x < 16u; x <<= 1) rm = __builtin_fmaxf(rm, shfl_xor_f(rm, x));
          const float mn = __builtin_fmaxf(m[v], rm);
          c[v] = __builtin_exp2f(m[v] - mn);
          const float p0 = __builtin_exp2f(s0 - mn), p1 = __builtin_exp2f(s1 - mn);
          ls[v] = ls[v] * c[v] + p0 + p1;
          m[v] = mn;
          LDSP f16 *pr = fa_p[w] + (2u * v + hl) * FA_VS;
          pr[rl] = (f16)p0;
          pr[16u + rl] = (f16)p1;
        }
      }
      __asm__ volatile(IE_ASM_WAIT_DS ::: "memory");
      iwc_h16 pa[2];
      for (u32 kk = 0; kk < 2u; kk++) pa[kk] = fa11_ld(fa_p[w] + rl * FA_VS + 16u * kk);
#pragma unroll
      for (u32 nt = 0; nt < FA_DC / 16u; nt++) {
        if (16u * nt >= nc) continue;
        for (u32 v = 0; v < 8u; v++) o[nt][v] *= c[v];
#pragma unroll
        for (u32 kk = 0; kk < 2u; kk++)
          o[nt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(pa[kk], fa11_ld(fa_vt + (16u * nt + rl) * FA_VS + 16u * kk), o[nt]);
      }
    }
    lbarrier();
  }
  if (on) {
    float inv[8];
    for (u32 v = 0; v < 8u; v++) {
      float x = ls[v];
      for (u32 s = 1u; s < 16u; s <<= 1) x += shfl_xor_f(x, s);
      inv[v] = 1.0f / x;
    }
#pragma unroll
    for (u32 nt = 0; nt < FA_DC / 16u; nt++) {
      if (16u * nt >= nc) continue;
      for (u32 v = 0; v < 8u; v++) {
        const u32 tk = t0 + 2u * v + hl, d = c0 + 16u * nt + rl;
        if (tk >= T) continue;
        float x = o[nt][v] * inv[v];
        if (gate) x = x * sigmoidf(((const G float *)((const G u8 *)gate + (unsigned long)tk * gs))[h * gstride + d]);
        ((G float *)((G u8 *)out + (unsigned long)tk * os))[h * hd + d] = x;
      }
    }
  }
}
#endif

#if defined(__GFX11__) && !defined(IE_KV_Q4) && !defined(IE_KV_Q8) && !defined(IE_KV_F32)
/* === Patch 13A: Specialized hd=256 2-Barrier FlashAttention + Fused Q8/Dead-B === */
static inline __attribute__((always_inline)) float fa13_exp2f(float x) {
#if defined(__AMDGCN__)
  float r;
  __asm__("v_exp_f32 %0, %1" : "=v"(r) : "v"(x));
  return r;
#else
  return __builtin_exp2f(x);
#endif
}

static inline __attribute__((always_inline)) float fa13_dpp_max(float x) {
  x = __builtin_fmaxf(x, I2F(__builtin_amdgcn_update_dpp(F2I(x), F2I(x), 0xB1, 0xF, 0xF, false)));
  x = __builtin_fmaxf(x, I2F(__builtin_amdgcn_update_dpp(F2I(x), F2I(x), 0x4E, 0xF, 0xF, false)));
  return x;
}

#define fa13_swz_f(x, pat) I2F(__builtin_amdgcn_ds_swizzle(F2I((x)), (pat)))

static inline __attribute__((always_inline)) float fa13_fast_sig(float g) {
  const float gc = __builtin_fminf(__builtin_fmaxf(g, -88.0f), 88.0f);
  const float dn = 1.0f + fa13_exp2f(-gc * 1.4426950408889634f);
  const float rc = __builtin_amdgcn_rcpf(dn);
  return rc * (2.0f - dn * rc);
}

/* Fused 16-lane half-wave Q8_0 quant for 32 contiguous dims (x0=d0, x1=d0+16) of one uniform token tk.
 * Uses only intra-half-wave DPP + ds_swizzle (0x101F/0x201F) -> zero divergence even for odd T! */
static inline __attribute__((always_inline)) void fa13_quant_blk(float x0, float x1, u32 rl, u32 gb, u32 nb, G u8 *qt) {
  float am = fa13_dpp_max(__builtin_fmaxf(__builtin_fabsf(x0), __builtin_fabsf(x1)));
  am = __builtin_fmaxf(am, fa13_swz_f(am, 0x101F));
  am = __builtin_fmaxf(am, fa13_swz_f(am, 0x201F));
  const float d = am / 127.0f;
  const float inv_d = d != 0.0f ? (1.0f / d) : 0.0f;
  int q0 = (int)__builtin_roundf(x0 * inv_d);
  q0 = q0 > 127 ? 127 : (q0 < -127 ? -127 : q0);
  int q1 = (int)__builtin_roundf(x1 * inv_d);
  q1 = q1 > 127 ? 127 : (q1 < -127 ? -127 : q1);
  ((G i8 *)qt)[gb * 32u + rl] = (i8)q0;
  ((G i8 *)qt)[gb * 32u + 16u + rl] = (i8)q1;
  u32 s = (u32)(q0 + q1);
  s += (u32)__builtin_amdgcn_update_dpp((int)s, (int)s, 0xB1, 0xF, 0xF, false);
  s += (u32)__builtin_amdgcn_update_dpp((int)s, (int)s, 0x4E, 0xF, 0xF, false);
  s += (u32)__builtin_amdgcn_ds_swizzle((int)s, 0x101F);
  s += (u32)__builtin_amdgcn_ds_swizzle((int)s, 0x201F);
  if (rl == 0u) {
    ((G float *)(qt + 32u * nb))[gb] = d;
    ((G u32 *)(qt + 36u * nb))[gb] = s;
  }
}

/* --- Kernel 1: ie_attn_fa_hd256_v2 (nparts=1, hd=256, 240v/w=6, 48,640 B LDS, 2 lbarriers, -33% WMMAs!) --- */
#define FA13_KS 264u
#define FA13_VS 40u
static LDS f16 fa13_k[32u * FA13_KS];     /* 16,896 B */
static LDS f16 fa13_vt[256u * FA13_VS];   /* 20,480 B */
static LDS f16 fa13_p[8u][16u * FA13_VS]; /* 10,240 B */
static LDS float fa13_m[8u][16u];         /*    512 B */
static LDS float fa13_ls[8u][16u];        /*    512 B -> total 48,640 B <= 65,536 B */

KERNEL ie_attn_fa_hd256_v2(const G float *q, const G kvt *kc, const G kvt *vc, G float *out, u32 pos0, u32 hd,
                           u32 n_head, u32 n_kv, const G float *gate, u32 gstride, u32 qs, u32 os, u32 gs, u32 T,
                           G u8 *qo, u32 oqs) {
  (void)hd;
  const u32 ga = n_head / n_kv, ngroups = (ga + 7u) / 8u;
  const u32 ntile = (T + 15u) / 16u;
  const u32 raw_tile = wgid() % ntile, tile = ntile - 1u - raw_tile;
  const u32 gsub = (wgid() / ntile) % ngroups, kh = wgid() / (ntile * ngroups), t0 = 16u * tile;
  const u32 kvd = n_kv * 256u, t_id = tid();
  const u32 h = kh * ga + 8u * gsub + (t_id >> 5);
  const int on = 8u * gsub + (t_id >> 5) < ga;
  const u32 tlast = t0 + 15u < T ? t0 + 15u : T - 1u, kend = pos0 + tlast + 1u;
  const float scale = 1.4426950408889634f * 0.0625f;

  h8 qa[16];
  if (on) {
    const u32 l0 = t_id & 31u, hl0 = l0 >> 4, rl0 = l0 & 15u;
    const u32 tq = t0 + rl0 < T ? t0 + rl0 : T - 1u;
    const G f32x4 *qr4 = (const G f32x4 *)((const G float *)((const G u8 *)q + (unsigned long)tq * qs) + h * 256u);
#pragma unroll
    for (u32 ks = 0; ks < 16u; ks++) {
      const f32x4 v0 = qr4[ks * 4u + hl0 * 2u] * scale;
      const f32x4 v1 = qr4[ks * 4u + hl0 * 2u + 1u] * scale;
      qa[ks] = (h8){(f16)v0.x, (f16)v0.y, (f16)v0.z, (f16)v0.w, (f16)v1.x, (f16)v1.y, (f16)v1.z, (f16)v1.w};
    }
  }

  v8f o[16];
  const v8f zero = (v8f)(0.0f);
#pragma unroll
  for (u32 nt = 0; nt < 16u; nt++) o[nt] = zero;
  if (on && (t_id & 15u) == 0u) {
    const u32 w0 = t_id >> 5, hl0 = (t_id & 31u) >> 4;
#pragma unroll
    for (u32 v = 0; v < 8u; v++) {
      fa13_m[w0][2u * v + hl0] = -__builtin_inff();
      fa13_ls[w0][2u * v + hl0] = 0.0f;
    }
  }

  for (u32 kb = 0u; kb < kend; kb += 32u) {
    u32 ti = t_id;
    __asm__ volatile("" : "+v"(ti));
    const u32 kr0 = ti >> 5, ke8 = ti & 31u;
    const G kvt *kc_h = kc + kh * 256u + 8u * ke8;
    const G kvt *vc_h = vc + kh * 256u + 8u * ke8;
    const int full = kb + 31u <= pos0 + t0;
#pragma unroll
    for (u32 b2 = 0; b2 < 2u; b2++) {
      u32x4 kbuf[2];
      if (full) {
#pragma unroll
        for (u32 s = 0; s < 2u; s++) kbuf[s] = *(const G u32x4 *)(kc_h + (unsigned long)(kb + kr0 + 8u * (2u * b2 + s)) * kvd);
      } else {
#pragma unroll
        for (u32 s = 0; s < 2u; s++) {
          const u32 p = kb + kr0 + 8u * (2u * b2 + s);
          kbuf[s] = (p < kend) ? *(const G u32x4 *)(kc_h + (unsigned long)p * kvd) : (u32x4)(0u);
        }
      }
#pragma unroll
      for (u32 s = 0; s < 2u; s++) *(LDSP u32x4 *)(fa13_k + (kr0 + 8u * (2u * b2 + s)) * FA13_KS + 8u * ke8) = kbuf[s];
    }
#pragma unroll
    for (u32 b2 = 0; b2 < 2u; b2++) {
      u32x4 vbuf[2];
      if (full) {
#pragma unroll
        for (u32 s = 0; s < 2u; s++) vbuf[s] = *(const G u32x4 *)(vc_h + (unsigned long)(kb + kr0 + 8u * (2u * b2 + s)) * kvd);
      } else {
#pragma unroll
        for (u32 s = 0; s < 2u; s++) {
          const u32 p = kb + kr0 + 8u * (2u * b2 + s);
          vbuf[s] = (p < kend) ? *(const G u32x4 *)(vc_h + (unsigned long)p * kvd) : (u32x4)(0u);
        }
      }
#pragma unroll
      for (u32 s = 0; s < 2u; s++) {
        const u32 r = kr0 + 8u * (2u * b2 + s);
        const h8 vh = __builtin_bit_cast(h8, vbuf[s]);
#pragma unroll
        for (u32 e = 0; e < 8u; e++) fa13_vt[(8u * ke8 + e) * FA13_VS + r] = vh[e];
      }
    }
    lbarrier();

    if (on) {
      u32 ti2 = t_id;
      __asm__ volatile("" : "+v"(ti2));
      const u32 w_k = ti2 >> 5, hl_k = (ti2 & 31u) >> 4, rl_k = ti2 & 15u;
      v8f s0 = zero, s1 = zero;
#pragma unroll
      for (u32 ks = 0; ks < 16u; ks++) {
        iwc_u4 q4 = __builtin_bit_cast(iwc_u4, qa[ks]);
        __asm__ volatile("" : "+v"(q4));
        const iwc_h16 qk = __builtin_bit_cast(iwc_h16, iwc_ab4(q4));
        s0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(qk, fa11_ld(fa13_k + rl_k * FA13_KS + 16u * ks), s0);
        __asm__ volatile("" : "+v"(s0));
        s1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(qk, fa11_ld(fa13_k + (16u + rl_k) * FA13_KS + 16u * ks), s1);
        __asm__ volatile("" : "+v"(s1));
      }

      if (!full) {
        const u32 k0 = kb + rl_k, k1 = kb + 16u + rl_k, tp0 = pos0 + t0 + hl_k;
#pragma unroll
        for (u32 v = 0; v < 8u; v++) {
          const u32 tp = tp0 + 2u * v;
          if (k0 > tp) s0[v] = -__builtin_inff();
          if (k1 > tp) s1[v] = -__builtin_inff();
        }
      }
#pragma unroll
      for (u32 v = 0; v < 8u; v++) {
        float rm = fa13_dpp_max(__builtin_fmaxf(s0[v], s1[v]));
        rm = __builtin_fmaxf(rm, fa13_swz_f(rm, 0x101F));
        rm = __builtin_fmaxf(rm, fa13_swz_f(rm, 0x201F));
        const u32 row = 2u * v + hl_k;
        const float m_old = fa13_m[w_k][row];
        const float mn = __builtin_fmaxf(m_old, rm);
        const float cf = fa13_exp2f(m_old - mn);
        const float p0 = fa13_exp2f(s0[v] - mn), p1 = fa13_exp2f(s1[v] - mn);
        float ps = p0 + p1;
        ps += I2F(__builtin_amdgcn_update_dpp(F2I(ps), F2I(ps), 0xB1, 0xF, 0xF, false));
        ps += I2F(__builtin_amdgcn_update_dpp(F2I(ps), F2I(ps), 0x4E, 0xF, 0xF, false));
        ps += fa13_swz_f(ps, 0x101F);
        ps += fa13_swz_f(ps, 0x201F);
        if (rl_k == 0u) {
          fa13_m[w_k][row] = mn;
          fa13_ls[w_k][row] = fa13_ls[w_k][row] * cf + ps;
        }
        LDSP f16 *pr = fa13_p[w_k] + row * FA13_VS;
        pr[rl_k] = (f16)p0;
        pr[16u + rl_k] = (f16)p1;
#pragma unroll
        for (u32 nt = 0; nt < 16u; nt++) {
          o[nt][v] *= cf;
          __asm__ volatile("" : "+v"(o[nt]));
        }
        __asm__ volatile("" : "+v"(s0), "+v"(s1));
      }
      __asm__ volatile(IE_ASM_WAIT_DS ::: "memory");
      {
        const iwc_h16 pa0 = fa11_ld(fa13_p[w_k] + rl_k * FA13_VS);
#pragma unroll
        for (u32 nt = 0; nt < 16u; nt++) {
          o[nt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(pa0, fa11_ld(fa13_vt + (16u * nt + rl_k) * FA13_VS), o[nt]);
          __asm__ volatile("" : "+v"(o[nt]));
        }
      }
      {
        const iwc_h16 pa1 = fa11_ld(fa13_p[w_k] + rl_k * FA13_VS + 16u);
#pragma unroll
        for (u32 nt = 0; nt < 16u; nt++) {
          o[nt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(pa1, fa11_ld(fa13_vt + (16u * nt + rl_k) * FA13_VS + 16u), o[nt]);
          __asm__ volatile("" : "+v"(o[nt]));
        }
      }
    }
    lbarrier();
  }

  if (on) {
    const u32 w = t_id >> 5, l = t_id & 31u, hl = l >> 4, rl = l & 15u;
    const u32 nb_tot = n_head * 8u;
    float inv[8];
#pragma unroll
    for (u32 v = 0; v < 8u; v++) inv[v] = 1.0f / fa13_ls[w][2u * v + hl];
#pragma unroll
    for (u32 bk = 0; bk < 8u; bk++) {
      const u32 d0 = 32u * bk + rl, d1 = d0 + 16u, gb = h * 8u + bk;
#pragma unroll
      for (u32 v = 0; v < 8u; v++) {
        const u32 tk = t0 + 2u * v + hl;
        if (tk >= T) continue;
        float x0 = o[2u * bk][v] * inv[v];
        float x1 = o[2u * bk + 1u][v] * inv[v];
        if (gate) {
          const G float *gr = (const G float *)((const G u8 *)gate + (unsigned long)tk * gs) + h * gstride;
          x0 *= fa13_fast_sig(gr[d0]);
          x1 *= fa13_fast_sig(gr[d1]);
        }
        if (out) {
          G float *orow = (G float *)((G u8 *)out + (unsigned long)tk * os) + h * 256u;
          orow[d0] = x0;
          orow[d1] = x1;
        }
        if (qo) fa13_quant_blk(x0, x1, rl, gb, nb_tot, qo + (unsigned long)tk * oqs);
      }
    }
  }
}

#if defined(__GFX11__) && !defined(IE_KV_Q4) && !defined(IE_KV_Q8) && !defined(IE_KV_F32)
/* === Patch 15B: ie_attn_fa_hd256_v3 (Split-D 2-WG/CU nparts=1 hd=256 FA + L2 GQA Lockstep) === */
typedef f16 fa15_h16 __attribute__((ext_vector_type(16)));
typedef f16 fa15_h4  __attribute__((ext_vector_type(4)));
typedef u32 fa15_u2  __attribute__((ext_vector_type(2)));

static LDS struct {
  union {
    fa15_h16 k[32u][16u];            /* 16,384 B: K[tk][ch ^ (tk & 15)] */
    float s_red[2u][4u][2u][8u][32u];/* 16,384 B: partial Q*K^T (lane-inner -> 0 bank conflicts) */
    fa15_u2 v[256u][8u];             /* 16,384 B: transposed V[d][q4_swz*2 + sub] (4 f16s = u32x2) */
    float ep[16u][256u];             /* 16,384 B: epilogue transpose (16 toks x 256 dims) */
  } kv;                              /* 16,384 B */
  f16 p[2u][16u][40u];               /*  2,560 B: P_f16[w_q][row][k] (stride 40 -> 0 bank conflicts) */
  float alpha[2u][16u];              /*    128 B */
  float l_inv[2u][16u];              /*    128 B */
} fa15_lds __attribute__((aligned(16))); /* 19,200 B -> 3 WGs/CU LDS cap, 2 WGs/CU @ <=192v! */

static inline __attribute__((always_inline)) float fa15_max16(float x) {
  x = fa13_dpp_max(x);
  x = __builtin_fmaxf(x, fa13_swz_f(x, 0x101F));
  x = __builtin_fmaxf(x, fa13_swz_f(x, 0x201F));
  return x;
}
static inline __attribute__((always_inline)) float fa15_sum16(float x) {
  x += I2F(__builtin_amdgcn_update_dpp(F2I(x), F2I(x), 0xB1, 0xF, 0xF, false));
  x += I2F(__builtin_amdgcn_update_dpp(F2I(x), F2I(x), 0x4E, 0xF, 0xF, false));
  x += fa13_swz_f(x, 0x101F);
  x += fa13_swz_f(x, 0x201F);
  return x;
}

KERNEL ie_attn_fa_hd256_v3(const G float *q, const G kvt *kc, const G kvt *vc, G float *out, u32 pos0, u32 hd,
                           u32 n_head, u32 n_kv, const G float *gate, u32 gstride, u32 qs, u32 os, u32 gs, u32 T,
                           G u8 *qo, u32 oqs) {
  (void)hd;
  const u32 ga = n_head / n_kv;
  const u32 n_tiles = (T + 31u) >> 5u;
  /* L2 GQA Lockstep grid: gh varies fastest so all 8 Q-heads of (kv_h, tile_id) read same KV simultaneously! */
  const u32 wid = wgid();
  const u32 gh = wid % ga;
  const u32 tmp = wid / ga;
  const u32 raw_tile = tmp % n_tiles;
  const u32 kv_h = tmp / n_tiles;
  if (kv_h >= n_kv) return;
  const u32 tile_id = n_tiles - 1u - raw_tile;
  const u32 t0_blk = tile_id << 5u;
  const u32 head = kv_h * ga + gh;

  const u32 kv_stride = n_kv * 256u;
  const u32 t0 = tid(), w = t0 >> 5u, l = lane(), h = l >> 4u, c = l & 15u;
  const u32 w_q = w >> 2u, w_d = w & 3u;
  const u32 q_row = t0_blk + 16u * w_q + c;

  /* 1. Load Q into 32 VGPRs pre-scaled by (1/sqrt(256) * log2(e)) -> saves 3 muls/row in softmax! */
  const float qscale = 0.0625f * 1.4426950408889634f;
  fa15_h16 q_reg[4];
  {
    const u32 qt = q_row < T ? q_row : T - 1u;
    const G f32x4 *p4 = (const G f32x4 *)((const G float *)((const G u8 *)q + (unsigned long)qt * qs)
                                          + (unsigned long)head * 256u + 64u * w_d);
#pragma unroll
    for (u32 ds = 0u; ds < 4u; ds++) {
      const f32x4 a0 = p4[4u * ds + 0u] * qscale;
      const f32x4 a1 = p4[4u * ds + 1u] * qscale;
      const f32x4 a2 = p4[4u * ds + 2u] * qscale;
      const f32x4 a3 = p4[4u * ds + 3u] * qscale;
      q_reg[ds] = (fa15_h16){
          (f16)a0.x, (f16)a0.y, (f16)a0.z, (f16)a0.w,
          (f16)a1.x, (f16)a1.y, (f16)a1.z, (f16)a1.w,
          (f16)a2.x, (f16)a2.y, (f16)a2.z, (f16)a2.w,
          (f16)a3.x, (f16)a3.y, (f16)a3.z, (f16)a3.w};
    }
  }

  v8f o_reg[4];
#pragma unroll
  for (u32 di = 0u; di < 4u; di++) o_reg[di] = (v8f)(0.0f);

  float m_row[2] = {-1e30f, -1e30f};
  float l_row[2] = {0.0f, 0.0f};

  const u32 max_pos = pos0 + (t0_blk + 31u < T ? (t0_blk + 31u) : (T - 1u));
  const u32 k_end = max_pos + 1u;
  const u32 k_tiles = (k_end + 31u) >> 5u;

  const u32 k_tk0 = t0 >> 4u, k_ch = t0 & 15u;
  const u32 v_tk0 = w << 2u;
  const G kvt *kc_h = kc + (unsigned long)kv_h * 256u + k_ch * 16u;
  const G kvt *vc_h = vc + (unsigned long)kv_h * 256u + l * 8u;

  u32x4 kv_buf[4];
#define FA15_FETCH_K(kb_)                                                                         \
  do {                                                                                            \
    const u32 _r0 = ((kb_) + k_tk0 < k_end) ? ((kb_) + k_tk0) : 0u;                               \
    const u32 _r1 = ((kb_) + k_tk0 + 16u < k_end) ? ((kb_) + k_tk0 + 16u) : 0u;                   \
    const G u32x4 *_p0 = (const G u32x4 *)(kc_h + (unsigned long)_r0 * kv_stride);                \
    const G u32x4 *_p1 = (const G u32x4 *)(kc_h + (unsigned long)_r1 * kv_stride);                \
    kv_buf[0] = _p0[0]; kv_buf[1] = _p0[1];                                                       \
    kv_buf[2] = _p1[0]; kv_buf[3] = _p1[1];                                                       \
  } while (0)
#define FA15_STORE_K()                                                                            \
  do {                                                                                            \
    LDSP u32x4 *_d0 = (LDSP u32x4 *)&fa15_lds.kv.k[k_tk0][k_ch ^ k_tk0];                          \
    LDSP u32x4 *_d1 = (LDSP u32x4 *)&fa15_lds.kv.k[k_tk0 + 16u][k_ch ^ k_tk0];                    \
    _d0[0] = kv_buf[0]; _d0[1] = kv_buf[1];                                                       \
    _d1[0] = kv_buf[2]; _d1[1] = kv_buf[3];                                                       \
  } while (0)

  FA15_FETCH_K(0u);
  FA15_STORE_K();
  lbarrier();

  for (u32 kt = 0u; kt < k_tiles; kt++) {
    const u32 kb = kt << 5u;
    const int more = (kt + 1u < k_tiles);

    /* 1. Issue V(kb) loads into shared kv_buf[0..3] overlapped behind Q*K^T WMMAs! */
#pragma unroll
    for (u32 vi = 0u; vi < 4u; vi++) {
      const u32 vp = kb + v_tk0 + vi;
      const u32 vr = (vp < k_end) ? vp : 0u;
      kv_buf[vi] = *(const G u32x4 *)(vc_h + (unsigned long)vr * kv_stride);
    }

    /* 2. Q * K^T (8 native gfx11 WMMAs, ping-pong bk0/bk1 -> 0 cold LDS stalls!) */
    __builtin_amdgcn_s_setprio(1);
    v8f s0 = (v8f)(0.0f), s1 = (v8f)(0.0f);
    {
      u32 ck = c;
      __asm__ volatile("" : "+v"(ck));
      fa15_h16 bk0 = fa15_lds.kv.k[ck][(4u * w_d) ^ ck];
      __asm__ volatile("" : "+v"(bk0));
#pragma unroll
      for (u32 ds = 0u; ds < 4u; ds++) {
        fa15_h16 bk1 = fa15_lds.kv.k[16u + ck][(4u * w_d + ds) ^ ck];
        __asm__ volatile("" : "+v"(bk1));
        s0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(q_reg[ds], bk0, s0);
        __asm__ volatile("" : "+v"(s0));
        if (ds + 1u < 4u) {
          bk0 = fa15_lds.kv.k[ck][(4u * w_d + ds + 1u) ^ ck];
          __asm__ volatile("" : "+v"(bk0));
        }
        s1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(q_reg[ds], bk1, s1);
        __asm__ volatile("" : "+v"(s1));
      }
    }
    __builtin_amdgcn_s_setprio(0);

    /* 3. Reduce S across 4 w_d waves via lane-inner s_red (0 bank conflicts!) */
    lbarrier();
#pragma unroll
    for (u32 v = 0u; v < 8u; v++) {
      fa15_lds.kv.s_red[w_q][w_d][0][v][l] = s0[v];
      fa15_lds.kv.s_red[w_q][w_d][1][v][l] = s1[v];
    }
    lbarrier();

    /* 4. 4x-parallelized branchless softmax (only 4 Q-rows/wave, pre-scaled by log2e!) */
    const u32 k0_pos = kb + c, k1_pos = kb + 16u + c;
#pragma unroll
    for (u32 iv = 0u; iv < 2u; iv++) {
      const u32 v = 2u * w_d + iv;
      const u32 r_loc = 2u * v + h;
      const u32 q_pos = pos0 + t0_blk + 16u * w_q + r_loc;
      float sv0 = fa15_lds.kv.s_red[w_q][0][0][v][l] + fa15_lds.kv.s_red[w_q][1][0][v][l] +
                  fa15_lds.kv.s_red[w_q][2][0][v][l] + fa15_lds.kv.s_red[w_q][3][0][v][l];
      float sv1 = fa15_lds.kv.s_red[w_q][0][1][v][l] + fa15_lds.kv.s_red[w_q][1][1][v][l] +
                  fa15_lds.kv.s_red[w_q][2][1][v][l] + fa15_lds.kv.s_red[w_q][3][1][v][l];
      const int v0 = (k0_pos <= q_pos && k0_pos < k_end);
      const int v1 = (k1_pos <= q_pos && k1_pos < k_end);
      if (!v0) sv0 = -1e30f;
      if (!v1) sv1 = -1e30f;
      const float rmax = fa15_max16(__builtin_fmaxf(sv0, sv1));
      const float m_new = __builtin_fmaxf(m_row[iv], rmax);
      const float alp = fa13_exp2f(m_row[iv] - m_new);
      const float e0 = fa13_exp2f(sv0 - m_new);
      const float e1 = fa13_exp2f(sv1 - m_new);
      const float p0 = v0 ? e0 : 0.0f;
      const float p1 = v1 ? e1 : 0.0f;
      l_row[iv] = l_row[iv] * alp + (p0 + p1);
      m_row[iv] = m_new;
      fa15_lds.p[w_q][r_loc][c] = (f16)p0;
      fa15_lds.p[w_q][r_loc][16u + c] = (f16)p1;
      if (c == 0u) fa15_lds.alpha[w_q][r_loc] = alp;
    }

    /* 5. Store transposed V(kb) into kv.v via v_perm_b32 (16 perms + 8 ds_store_b64!), then prefetch K! */
    lbarrier();
    {
      const u32 q4 = w >> 1u, sub = w & 1u;
#pragma unroll
      for (u32 p = 0u; p < 4u; p++) {
        const u32 b0 = kv_buf[0][p], b1 = kv_buf[1][p], b2 = kv_buf[2][p], b3 = kv_buf[3][p];
        const u32 d0 = l * 8u + 2u * p;
        const u32 d1 = d0 + 1u;
        const u32 swz0 = (d0 & 3u) ^ ((d0 >> 3u) & 3u);
        const u32 swz1 = (d1 & 3u) ^ ((d1 >> 3u) & 3u);
        fa15_lds.kv.v[d0][((q4 ^ swz0) << 1u) | sub] = (fa15_u2){
            __builtin_amdgcn_perm(b1, b0, 0x05040100u),
            __builtin_amdgcn_perm(b3, b2, 0x05040100u)};
        fa15_lds.kv.v[d1][((q4 ^ swz1) << 1u) | sub] = (fa15_u2){
            __builtin_amdgcn_perm(b1, b0, 0x07060302u),
            __builtin_amdgcn_perm(b3, b2, 0x07060302u)};
      }
    }
    if (more) FA15_FETCH_K(kb + 32u);
    lbarrier();

    /* 6. Single-ballot guarded rescale (0 cndmasks!) + ping-pong P * V (8 WMMAs, 0 cold LDS waits!) */
    __builtin_amdgcn_s_setprio(1);
    {
      float alps[8];
      u32 any_r = 0u;
#pragma unroll
      for (u32 v = 0u; v < 8u; v++) {
        alps[v] = fa15_lds.alpha[w_q][2u * v + h];
        any_r |= (alps[v] != 1.0f);
      }
      if (__builtin_expect(__builtin_amdgcn_ballot_w32(any_r) != 0u, 0)) {
#pragma unroll
        for (u32 v = 0u; v < 8u; v++) {
          const float a = alps[v];
          o_reg[0][v] *= a; o_reg[1][v] *= a;
          o_reg[2][v] *= a; o_reg[3][v] *= a;
        }
      }
    }
    {
      u32 ck2 = c;
      __asm__ volatile("" : "+v"(ck2));
      const u32 d0 = 64u * w_d + ck2, d1 = d0 + 16u, d2 = d0 + 32u, d3 = d0 + 48u;
      const u32 s0 = (d0 & 3u) ^ ((d0 >> 3u) & 3u);
      const u32 s1 = (d1 & 3u) ^ ((d1 >> 3u) & 3u);
      const u32 s2 = (d2 & 3u) ^ ((d2 >> 3u) & 3u);
      const u32 s3 = (d3 & 3u) ^ ((d3 >> 3u) & 3u);
#define FA15_LOAD_V(dst_, d_, sw_, lo_, hi_) do { \
      u32x4 _va[2] = { *(const LDSP u32x4 *)&fa15_lds.kv.v[(d_)][((lo_) ^ (sw_)) << 1u], \
                       *(const LDSP u32x4 *)&fa15_lds.kv.v[(d_)][((hi_) ^ (sw_)) << 1u] }; \
      (dst_) = __builtin_bit_cast(fa15_h16, _va); \
      __asm__ volatile("" : "+v"(dst_)); \
    } while (0)

      const fa15_h16 pa0 = *(const LDSP fa15_h16 *)&fa15_lds.p[w_q][ck2][0u];
      fa15_h16 bv0, bv1;
      FA15_LOAD_V(bv0, d0, s0, 0u, 1u);
      FA15_LOAD_V(bv1, d1, s1, 0u, 1u);
      o_reg[0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(pa0, bv0, o_reg[0]);
      __asm__ volatile("" : "+v"(o_reg[0]));
      FA15_LOAD_V(bv0, d2, s2, 0u, 1u);
      o_reg[1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(pa0, bv1, o_reg[1]);
      __asm__ volatile("" : "+v"(o_reg[1]));
      FA15_LOAD_V(bv1, d3, s3, 0u, 1u);
      o_reg[2] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(pa0, bv0, o_reg[2]);
      __asm__ volatile("" : "+v"(o_reg[2]));
      const fa15_h16 pa1 = *(const LDSP fa15_h16 *)&fa15_lds.p[w_q][ck2][16u];
      FA15_LOAD_V(bv0, d0, s0, 2u, 3u);
      o_reg[3] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(pa0, bv1, o_reg[3]);
      __asm__ volatile("" : "+v"(o_reg[3]));

      FA15_LOAD_V(bv1, d1, s1, 2u, 3u);
      o_reg[0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(pa1, bv0, o_reg[0]);
      __asm__ volatile("" : "+v"(o_reg[0]));
      FA15_LOAD_V(bv0, d2, s2, 2u, 3u);
      o_reg[1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(pa1, bv1, o_reg[1]);
      __asm__ volatile("" : "+v"(o_reg[1]));
      FA15_LOAD_V(bv1, d3, s3, 2u, 3u);
      o_reg[2] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(pa1, bv0, o_reg[2]);
      __asm__ volatile("" : "+v"(o_reg[2]));
      o_reg[3] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(pa1, bv1, o_reg[3]);
      __asm__ volatile("" : "+v"(o_reg[3]));
#undef FA15_LOAD_V
    }
    __builtin_amdgcn_s_setprio(0);

    if (more) {
      lbarrier();
      FA15_STORE_K();
      lbarrier();
    }
  }
#undef FA15_FETCH_K
#undef FA15_STORE_K

  /* 7. Finalize: reduce l_row ONCE via sum16, write gated out and/or fused Q8_0 qo */
  const float l0_tot = fa15_sum16(l_row[0]);
  const float l1_tot = fa15_sum16(l_row[1]);
  if (c == 0u) {
    fa15_lds.l_inv[w_q][2u * (2u * w_d + 0u) + h] = l0_tot > 0.0f ? (1.0f / l0_tot) : 0.0f;
    fa15_lds.l_inv[w_q][2u * (2u * w_d + 1u) + h] = l1_tot > 0.0f ? (1.0f / l1_tot) : 0.0f;
  }
  lbarrier();

  const u32 q_nb = (n_head * 256u) >> 5u;
  const u32 b_base = head * 8u;
#pragma unroll
  for (u32 qb = 0u; qb < 2u; qb++) {
    const u32 r_base = t0_blk + 16u * qb;
    if (r_base >= T) break;
    const u32 nr = (T - r_base < 16u) ? (T - r_base) : 16u;
    if (qb > 0u) lbarrier();
    if (w_q == qb) {
#pragma unroll
      for (u32 v = 0u; v < 8u; v++) {
        const u32 r_loc = 2u * v + h;
        const float inv = fa15_lds.l_inv[qb][r_loc];
#pragma unroll
        for (u32 di = 0u; di < 4u; di++) {
          fa15_lds.kv.ep[r_loc][64u * w_d + 16u * di + c] = o_reg[di][v] * inv;
        }
      }
    }
    lbarrier();
    for (u32 r_loc = 0u; r_loc < nr; r_loc++) {
      const u32 tok = r_base + r_loc;
      const u32 d = w * 32u + l;
      float val = fa15_lds.kv.ep[r_loc][d];
      if (gate) {
        const G float *gp = (const G float *)((const G u8 *)gate + (unsigned long)tok * gs)
                            + (unsigned long)head * gstride;
        val *= fa13_fast_sig(gp[d]);
      }
      if (out) {
        G float *op = (G float *)((G u8 *)out + (unsigned long)tok * os) + (unsigned long)head * 256u;
        op[d] = val;
      }
      if (qo) quant_wave(val, b_base + w, qo + (unsigned long)tok * oqs, q_nb);
    }
  }
}
#endif

/* --- Kernel 2: ie_attn_fa_w8 (nparts=2, 192v/w=8 = 2 WGs/CU!, 32,768 B XOR-swizzled LDS, 2 lbarriers!) --- */
static LDS f16 faw8_k[32u * 256u];     /* 16,384 B */
static LDS f16 faw8_vt[128u * 32u];    /*  8,192 B */
static LDS f16 faw8_p[8u][16u * 32u];  /*  8,192 B -> total 32,768 B = 2 WGs/CU! */

KERNEL ie_attn_fa_w8(const G float *q, const G kvt *kc, const G kvt *vc, G float *out, u32 pos0, u32 hd,
                     u32 n_head, u32 n_kv, const G float *gate, u32 gstride, u32 qs, u32 os, u32 gs, u32 T,
                     G u8 *qo, u32 oqs) {
  (void)hd;
  const u32 ga = n_head / n_kv, ngroups = (ga + 7u) / 8u;
  const u32 ntile = (T + 15u) / 16u;
  const u32 raw_tile = wgid() % ntile, tile = ntile - 1u - raw_tile;
  const u32 part = (wgid() / ntile) & 1u;
  const u32 gsub = (wgid() / (ntile * 2u)) % ngroups, kh = wgid() / (ntile * 2u * ngroups), t0 = 16u * tile;
  const u32 kvd = n_kv * 256u, t_id = tid();
  const u32 h = kh * ga + 8u * gsub + (t_id >> 5), c0 = part * 128u;
  const int on = 8u * gsub + (t_id >> 5) < ga;
  const u32 tlast = t0 + 15u < T ? t0 + 15u : T - 1u, kend = pos0 + tlast + 1u;
  const float scale = 1.4426950408889634f * 0.0625f;

  h8 qa[16];
  if (on) {
    const u32 l0 = t_id & 31u, hl0 = l0 >> 4, rl0 = l0 & 15u;
    const u32 tq = t0 + rl0 < T ? t0 + rl0 : T - 1u;
    const G f32x4 *qr4 = (const G f32x4 *)((const G float *)((const G u8 *)q + (unsigned long)tq * qs) + h * 256u);
#pragma unroll
    for (u32 ks = 0; ks < 16u; ks++) {
      const f32x4 v0 = qr4[ks * 4u + hl0 * 2u] * scale;
      const f32x4 v1 = qr4[ks * 4u + hl0 * 2u + 1u] * scale;
      qa[ks] = (h8){(f16)v0.x, (f16)v0.y, (f16)v0.z, (f16)v0.w, (f16)v1.x, (f16)v1.y, (f16)v1.z, (f16)v1.w};
    }
  }

  v8f o[8];
  const v8f zero = (v8f)(0.0f);
  float m[8], ls[8];
#pragma unroll
  for (u32 nt = 0; nt < 8u; nt++) o[nt] = zero;
#pragma unroll
  for (u32 v = 0; v < 8u; v++) m[v] = -__builtin_inff(), ls[v] = 0.0f;

  for (u32 kb = 0u; kb < kend; kb += 32u) {
    u32 ti = t_id;
    __asm__ volatile("" : "+v"(ti));
    const u32 kr0 = ti >> 5, ke8 = ti & 31u;
    const u32 vr0 = ti >> 4, ve8 = ti & 15u;
    const G kvt *kc_h = kc + kh * 256u + 8u * ke8;
    const G kvt *vc_h = vc + kh * 256u + c0 + 8u * ve8;
    const int full = kb + 31u <= pos0 + t0;
#pragma unroll
    for (u32 b2 = 0; b2 < 2u; b2++) {
      u32x4 kbuf[2];
      if (full) {
#pragma unroll
        for (u32 s = 0; s < 2u; s++) kbuf[s] = *(const G u32x4 *)(kc_h + (unsigned long)(kb + kr0 + 8u * (2u * b2 + s)) * kvd);
      } else {
#pragma unroll
        for (u32 s = 0; s < 2u; s++) {
          const u32 p = kb + kr0 + 8u * (2u * b2 + s);
          kbuf[s] = (p < kend) ? *(const G u32x4 *)(kc_h + (unsigned long)p * kvd) : (u32x4)(0u);
        }
      }
#pragma unroll
      for (u32 s = 0; s < 2u; s++) {
        const u32 r = kr0 + 8u * (2u * b2 + s);
        *(LDSP u32x4 *)(faw8_k + r * 256u + 8u * (ke8 ^ ((r & 3u) << 1))) = kbuf[s];
      }
    }
    {
      u32x4 vbuf[2];
      if (full) {
#pragma unroll
        for (u32 s = 0; s < 2u; s++) vbuf[s] = *(const G u32x4 *)(vc_h + (unsigned long)(kb + vr0 + 16u * s) * kvd);
      } else {
#pragma unroll
        for (u32 s = 0; s < 2u; s++) {
          const u32 p = kb + vr0 + 16u * s;
          vbuf[s] = (p < kend) ? *(const G u32x4 *)(vc_h + (unsigned long)p * kvd) : (u32x4)(0u);
        }
      }
#pragma unroll
      for (u32 s = 0; s < 2u; s++) {
        const u32 r = vr0 + 16u * s;
        const h8 vh = __builtin_bit_cast(h8, vbuf[s]);
#pragma unroll
        for (u32 e = 0; e < 8u; e++) {
          const u32 d = 8u * ve8 + e;
          faw8_vt[d * 32u + (r ^ ((d & 3u) << 3))] = vh[e];
        }
      }
    }
    lbarrier();

    if (on) {
      u32 ti2 = t_id;
      __asm__ volatile("" : "+v"(ti2));
      const u32 w_k = ti2 >> 5, hl_k = (ti2 & 31u) >> 4, rl_k = ti2 & 15u;
      v8f s0 = zero, s1 = zero;
#pragma unroll
      for (u32 ks = 0; ks < 16u; ks++) {
        iwc_u4 q4 = __builtin_bit_cast(iwc_u4, qa[ks]);
        __asm__ volatile("" : "+v"(q4));
        const iwc_h16 qk = __builtin_bit_cast(iwc_h16, iwc_ab4(q4));
        const u32 sw = (rl_k & 3u) << 1;
        const u32 c0a = (2u * ks) ^ sw, c0b = (2u * ks + 1u) ^ sw;
        {
          const iwc_u4 k0a = *(const LDSP iwc_u4 *)(faw8_k + rl_k * 256u + 8u * c0a);
          const iwc_u4 k0b = *(const LDSP iwc_u4 *)(faw8_k + rl_k * 256u + 8u * c0b);
          const iwc_h16 k0 = __builtin_bit_cast(iwc_h16, (iwc_u8){k0a[0], k0a[1], k0a[2], k0a[3], k0b[0], k0b[1], k0b[2], k0b[3]});
          s0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(qk, k0, s0);
          __asm__ volatile("" : "+v"(s0));
        }
        {
          const iwc_u4 k1a = *(const LDSP iwc_u4 *)(faw8_k + (16u + rl_k) * 256u + 8u * c0a);
          const iwc_u4 k1b = *(const LDSP iwc_u4 *)(faw8_k + (16u + rl_k) * 256u + 8u * c0b);
          const iwc_h16 k1 = __builtin_bit_cast(iwc_h16, (iwc_u8){k1a[0], k1a[1], k1a[2], k1a[3], k1b[0], k1b[1], k1b[2], k1b[3]});
          s1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(qk, k1, s1);
          __asm__ volatile("" : "+v"(s1));
        }
      }

      if (!full) {
        const u32 k0 = kb + rl_k, k1 = kb + 16u + rl_k, tp0 = pos0 + t0 + hl_k;
#pragma unroll
        for (u32 v = 0; v < 8u; v++) {
          const u32 tp = tp0 + 2u * v;
          if (k0 > tp) s0[v] = -__builtin_inff();
          if (k1 > tp) s1[v] = -__builtin_inff();
        }
      }
#pragma unroll
      for (u32 v = 0; v < 8u; v++) {
        float rm = fa13_dpp_max(__builtin_fmaxf(s0[v], s1[v]));
        rm = __builtin_fmaxf(rm, fa13_swz_f(rm, 0x101F));
        rm = __builtin_fmaxf(rm, fa13_swz_f(rm, 0x201F));
        const float mn = __builtin_fmaxf(m[v], rm);
        const float cf = fa13_exp2f(m[v] - mn);
        const float p0 = fa13_exp2f(s0[v] - mn), p1 = fa13_exp2f(s1[v] - mn);
        ls[v] = ls[v] * cf + p0 + p1;
        m[v] = mn;
        const u32 row = 2u * v + hl_k;
        LDSP f16 *pr = faw8_p[w_k] + row * 32u;
        pr[rl_k] = (f16)p0;
        pr[16u + rl_k] = (f16)p1;
#pragma unroll
        for (u32 nt = 0; nt < 8u; nt++) {
          o[nt][v] *= cf;
          __asm__ volatile("" : "+v"(o[nt]));
        }
        __asm__ volatile("" : "+v"(s0), "+v"(s1));
      }
      __asm__ volatile(IE_ASM_WAIT_DS ::: "memory");
      const u32 vsw = (rl_k & 3u) << 3;
      {
        const iwc_h16 pa0 = fa11_ld(faw8_p[w_k] + rl_k * 32u);
#pragma unroll
        for (u32 nt = 0; nt < 8u; nt++) {
          const LDSP f16 *vr = faw8_vt + (16u * nt + rl_k) * 32u;
          const iwc_u4 va0 = *(const LDSP iwc_u4 *)(vr + (0u ^ vsw));
          const iwc_u4 va1 = *(const LDSP iwc_u4 *)(vr + (8u ^ vsw));
          const iwc_h16 v0 = __builtin_bit_cast(iwc_h16, (iwc_u8){va0[0], va0[1], va0[2], va0[3], va1[0], va1[1], va1[2], va1[3]});
          o[nt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(pa0, v0, o[nt]);
          __asm__ volatile("" : "+v"(o[nt]));
        }
      }
      {
        const iwc_h16 pa1 = fa11_ld(faw8_p[w_k] + rl_k * 32u + 16u);
#pragma unroll
        for (u32 nt = 0; nt < 8u; nt++) {
          const LDSP f16 *vr = faw8_vt + (16u * nt + rl_k) * 32u;
          const iwc_u4 vb0 = *(const LDSP iwc_u4 *)(vr + (16u ^ vsw));
          const iwc_u4 vb1 = *(const LDSP iwc_u4 *)(vr + (24u ^ vsw));
          const iwc_h16 v1 = __builtin_bit_cast(iwc_h16, (iwc_u8){vb0[0], vb0[1], vb0[2], vb0[3], vb1[0], vb1[1], vb1[2], vb1[3]});
          o[nt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(pa1, v1, o[nt]);
          __asm__ volatile("" : "+v"(o[nt]));
        }
      }
    }
    lbarrier();
  }

  if (on) {
    const u32 l = t_id & 31u, hl = l >> 4, rl = l & 15u;
    const u32 nb_tot = n_head * 8u;
    float inv[8];
#pragma unroll
    for (u32 v = 0; v < 8u; v++) {
      float x = ls[v];
      x += I2F(__builtin_amdgcn_update_dpp(F2I(x), F2I(x), 0xB1, 0xF, 0xF, false));
      x += I2F(__builtin_amdgcn_update_dpp(F2I(x), F2I(x), 0x4E, 0xF, 0xF, false));
      x += fa13_swz_f(x, 0x101F);
      x += fa13_swz_f(x, 0x201F);
      inv[v] = 1.0f / x;
    }
#pragma unroll
    for (u32 bk = 0; bk < 4u; bk++) {
      const u32 d0 = c0 + 32u * bk + rl, d1 = d0 + 16u, gb = h * 8u + part * 4u + bk;
#pragma unroll
      for (u32 v = 0; v < 8u; v++) {
        const u32 tk = t0 + 2u * v + hl;
        if (tk >= T) continue;
        float x0 = o[2u * bk][v] * inv[v];
        float x1 = o[2u * bk + 1u][v] * inv[v];
        if (gate) {
          const G float *gr = (const G float *)((const G u8 *)gate + (unsigned long)tk * gs) + h * gstride;
          x0 *= fa13_fast_sig(gr[d0]);
          x1 *= fa13_fast_sig(gr[d1]);
        }
        if (out) {
          G float *orow = (G float *)((G u8 *)out + (unsigned long)tk * os) + h * 256u;
          orow[d0] = x0;
          orow[d1] = x1;
        }
        if (qo) fa13_quant_blk(x0, x1, rl, gb, nb_tot, qo + (unsigned long)tk * oqs);
      }
    }
  }
}
#endif

/* ie_attn_fa for flint prompt chunks: keys in a window of win (0: all), key
 * p in row p % len of kc, vc (a ring), sinks[h] in the denominator (or NULL). */
KERNEL ie_attn_fa_sw(const G float *q, const G kvt *kc, const G kvt *vc, G float *out, u32 pos0, u32 hd, u32 n_head,
                     u32 n_kv, u32 qs, u32 os, u32 T, u32 win, u32 len, const G float *sinks) {
  attn_fa_body(q, kc, vc, out, pos0, hd, n_head, n_kv, 0, 0u, qs, os, 0u, T, 1, win, len, sinks);
}

/* ie_attn_fa with S computed once (hd == 256): workgroup (kh, tile) = KV
 * head kh and the 16 tokens 16 tile .. + 15, all 256 output columns. Per
 * block of FA_NB keys: K and all of V^T to LDS; phase A: wave w < GA
 * computes S = Q K^T of head kh * GA + w (Q in its registers), the online
 * softmax of its rows, and writes P (fp16) and the rescale c of each row to
 * LDS; phase B: the GA * 16 output tiles (head, 16 columns) are spread
 * over all 8 waves, in registers: FA2_OA per wave w < GA (it also holds Q),
 * the rest on the other 8 - GA waves (<= FA2_OB each). Each does O = O * c
 * + P V for its tiles. At the end wave w < GA writes 1 / l of its rows to
 * LDS for the owners of the tiles. The two kinds of waves run separate
 * copies of the loop (fa2_run, the same barriers), so that their registers
 * are allocated apart. Per block, all K and V loads are issued before the
 * LDS stores (one wait for the memory, not one per load). The same arithmetic
 * per output element as ie_attn_fa
 * (S, P, the sums in the same order), so the same result. Needs GA <= 6. */
/* 4 KV elements as fp16 (the fp16 cache: as stored) */
#ifdef IE_KV_QUANT
#define KVH4(c, p, kh, e4) __builtin_convertvector(KVLD4(c, p, kh, e4), hk4)
#else
#define KVH4(c, p, kh, e4) kv_h4(c, ((unsigned long)(p) * kvd + (kh) * hd) / 4u + (e4))
#endif
#ifndef IE_KV_QUANT
static inline hk4 kv_h4(const G kvt *p, unsigned long i4) {
#ifdef IE_KV_F32
  return __builtin_convertvector(((const G kv4 *)p)[i4], hk4);
#else
  return ((const G kv4 *)p)[i4];
#endif
}
#endif
#define FA2_OA 9u
#define FA2_OB 21u
#define FA2_VS (FA_NB + FA2_VPAD)
struct fa2_ep_t {
  G float *out;
  const G float *gate;
  u32 gstride, os, gs, T, ntile;
};
static LDS f16 fa2_vt[256u * FA2_VS];
static LDS float fa2_c[8u][16u];
static LDS struct fa2_ep_t fa2_ep;
static inline __attribute__((always_inline)) void fa2_run(const G float *q, const G kvt *kc, const G kvt *vc,
                                                         u32 pos0, u32 n_head, u32 n_kv, u32 qs, u32 T,
                                                         const int dos, const u32 OT, u32 tb, u32 tn, v8f *o) {
  const u32 ntile = (T + 15u) / 16u, tile = wgid() % ntile, kh = wgid() / ntile, t0 = 16u * tile;
  const u32 hd = 256u, ga = n_head / n_kv, kvd = n_kv * hd, w = __builtin_amdgcn_readfirstlane(tid() >> 5);
  const u32 tlast = t0 + 15u < T ? t0 + 15u : T - 1u, kend = pos0 + tlast + 1u; /* keys 0 .. kend - 1 */
  h8 qa[16];
  if (dos) {
    const u32 l = lane(), hl = l >> 4, rl = l & 15u;
    const float scale = 1.0f / 16.0f; /* 1 / sqrt(256) */
    const u32 tq = t0 + rl < T ? t0 + rl : T - 1u;
    const G float *qr = (const G float *)((const G u8 *)q + (unsigned long)tq * qs) + (kh * ga + w) * hd;
#pragma unroll
    for (u32 ks = 0; ks < 16u; ks++)
#pragma unroll
      for (u32 e = 0; e < 8u; e++) qa[ks][e] = (f16)(qr[16u * ks + 8u * hl + e] * scale);
  }
  const v8f zero = (v8f)(0.0f);
  float m[8], ls[8];
#pragma unroll
  for (u32 t = 0; t < OT; t++) o[t] = zero;
  if (dos) {
#pragma unroll
    for (u32 v = 0; v < 8u; v++) m[v] = -__builtin_inff(), ls[v] = 0.0f;
  }
  for (u32 kb = 0; kb < kend; kb += FA_NB) {
    /* opaque copies of the thread/lane numbers: the LDS addresses are computed in the loop, not kept in registers */
    u32 to = tid(), lo = lane();
    __asm__ volatile("" : "+v"(to), "+v"(lo));
    const u32 hlo = lo >> 4, rlo = lo & 15u;
    { /* K loads -> LDS first, then V loads -> transposed LDS (keeps peak VGPR <= 240 under IE_KV_Q8) */
      hk4 xk[FA_NB * 64u / NT];
#pragma unroll
      for (u32 n = 0; n < FA_NB * 64u / NT; n++) {
        const u32 i4 = to + NT * n, r = i4 >> 6, e4 = i4 & 63u, p = kb + r;
        xk[n] = (hk4)(0.0f);
        if (p < kend) xk[n] = KVH4(kc, p, kh, e4);
      }
#pragma unroll
      for (u32 n = 0; n < FA_NB * 64u / NT; n++) {
        const u32 i4 = to + NT * n, r = i4 >> 6, e4 = i4 & 63u;
        *(LDSP hk4 *)(fa_k + r * FA_KS + 4u * e4) = xk[n];
      }
      __asm__ volatile("" ::: "memory");
      hk4 xv[(FA_NB / 4u) * 64u / NT][4];
#pragma unroll
      for (u32 n = 0; n < (FA_NB / 4u) * 64u / NT; n++) {
        const u32 j = to + NT * n, kq = j >> 6, e4 = j & 63u;
#pragma unroll
        for (u32 u = 0; u < 4u; u++) {
          const u32 p = kb + 4u * kq + u;
          xv[n][u] = (hk4)(0.0f);
          if (p < kend) xv[n][u] = KVH4(vc, p, kh, e4);
        }
      }
#pragma unroll
      for (u32 n = 0; n < (FA_NB / 4u) * 64u / NT; n++) {
        const u32 j = to + NT * n, kq = j >> 6, e4 = j & 63u;
#pragma unroll
        for (u32 c = 0; c < 4u; c++)
          *(LDSP hk4 *)(fa2_vt + (4u * e4 + c) * FA2_VS + 4u * kq) = (hk4){xv[n][0][c], xv[n][1][c], xv[n][2][c], xv[n][3][c]};
      }
    }
    barrier();
    if (dos) { /* phase A */
      v8f s[2];
#pragma unroll
      for (u32 j = 0; j < 2u; j++) {
        s[j] = zero;
#pragma unroll
        for (u32 ks = 0; ks < 16u; ks++) {
          const h8 kb8 = *(const LDSP h8 *)(fa_k + (16u * j + rlo) * FA_KS + 16u * ks + 8u * hlo);
          s[j] = IE_WMMA_F16(qa[ks], kb8, s[j]);
        }
      }
#pragma unroll
      for (u32 v = 0; v < 8u; v++) {
        const u32 tp = pos0 + t0 + 8u * hlo + v;
        const u32 k0 = kb + rlo, k1 = kb + 16u + rlo;
        const float s0 = k0 <= tp ? s[0][v] : -__builtin_inff(), s1 = k1 <= tp ? s[1][v] : -__builtin_inff();
        float rm = __builtin_fmaxf(s0, s1);
#pragma unroll
        for (u32 x = 1u; x < 16u; x <<= 1) rm = __builtin_fmaxf(rm, shfl_xor_f(rm, x));
        const float mn = __builtin_fmaxf(m[v], rm);
        const float c = __builtin_expf(m[v] - mn);
        const float p0 = __builtin_expf(s0 - mn), p1 = __builtin_expf(s1 - mn);
        ls[v] = ls[v] * c + p0 + p1;
        m[v] = mn;
        LDSP f16 *pr = fa_p[w] + (8u * hlo + v) * FA_VS;
        pr[rlo] = (f16)p0;
        pr[16u + rlo] = (f16)p1;
        if (rlo == 0u) fa2_c[w][8u * hlo + v] = c;
      }
    }
    barrier();
    h8 pa[2];
    float cr[8];
#pragma unroll
    for (u32 t = 0; t < OT; t++) { /* phase B: tiles tb .. tb + tn - 1 (head i / 16, columns 16 (i % 16) ..) */
      if (t < tn) {
        const u32 i = tb + t, hh = i >> 4, nt = i & 15u;
        if (t == 0u || nt == 0u) { /* a new head (uniform): its P and row rescales */
#pragma unroll
          for (u32 kk = 0; kk < 2u; kk++) pa[kk] = *(const LDSP h8 *)(fa_p[hh] + rlo * FA_VS + 16u * kk + 8u * hlo);
#pragma unroll
          for (u32 v = 0; v < 8u; v++) cr[v] = fa2_c[hh][8u * hlo + v];
        }
#pragma unroll
        for (u32 v = 0; v < 8u; v++) o[t][v] *= cr[v];
#pragma unroll
        for (u32 kk = 0; kk < 2u; kk++) {
          const h8 vb = *(const LDSP h8 *)(fa2_vt + (16u * nt + rlo) * FA2_VS + 16u * kk + 8u * hlo);
          o[t] = IE_WMMA_F16(pa[kk], vb, o[t]);
        }
      }
    }
    barrier();
  }
  u32 le = lane(), ge = wgid(); /* opaque: the epilogue's addresses are not computed before the loop */
  __asm__ volatile("" : "+v"(le), "+v"(ge));
  if (dos)
#pragma unroll
    for (u32 v = 0; v < 8u; v++) {
      float x = ls[v];
#pragma unroll
      for (u32 s = 1u; s < 16u; s <<= 1) x += shfl_xor_f(x, s);
      if ((le & 15u) == 0u) fa2_c[w][8u * (le >> 4) + v] = 1.0f / x;
    }
  barrier();
  G float *const out = fa2_ep.out;
  const G float *const gate = fa2_ep.gate;
  const u32 gstride = fa2_ep.gstride, os = fa2_ep.os, gs = fa2_ep.gs, Te = fa2_ep.T, nte = fa2_ep.ntile;
  const u32 hle = le >> 4, rle = le & 15u, t0e = 16u * (ge % nte), khe = ge / nte;
#pragma unroll
  for (u32 t = 0; t < OT; t++)
    if (t < tn) {
      const u32 i = tb + t, hh = i >> 4, nt = i & 15u, h = khe * ga + hh;
#pragma unroll
      for (u32 v = 0; v < 8u; v++) {
        const u32 tk = t0e + 8u * hle + v, d = 16u * nt + rle;
        if (tk >= Te) continue;
        float x = o[t][v] * fa2_c[hh][8u * hle + v];
        if (gate) x = x * sigmoidf(((const G float *)((const G u8 *)gate + (unsigned long)tk * gs))[h * gstride + d]);
        ((G float *)((G u8 *)out + (unsigned long)tk * os))[h * hd + d] = x;
      }
    }
}
KERNEL ie_attn_fa2(const G float *q, const G kvt *kc, const G kvt *vc, G float *out, u32 pos0, u32 hd, u32 n_head,
                   u32 n_kv, const G float *gate, u32 gstride, u32 qs, u32 os, u32 gs, u32 T) {
  (void)hd;
  if (T == 0u) return;
  if (tid() == 0u) {
    fa2_ep.out = out;
    fa2_ep.gate = gate;
    fa2_ep.gstride = gstride;
    fa2_ep.os = os;
    fa2_ep.gs = gs;
    fa2_ep.T = T;
    fa2_ep.ntile = (T + 15u) / 16u;
  }
  const u32 ga = n_head / n_kv, w = __builtin_amdgcn_readfirstlane(tid() >> 5), ntot = 16u * ga;
  const u32 na = FA2_OA * ga < ntot ? FA2_OA * ga : ntot; /* the tiles of the S waves */
  const u32 nbw = 8u - ga, per = (ntot - na + nbw - 1u) / nbw; /* the others: per wave (<= FA2_OB) */
  if (w < ga) {
    v8f oa[FA2_OA];
    const u32 tb = w * FA2_OA, tn = tb < na ? (na - tb < FA2_OA ? na - tb : FA2_OA) : 0u;
    fa2_run(q, kc, vc, pos0, n_head, n_kv, qs, T, 1, FA2_OA, tb, tn, oa);
  } else {
    v8f ob[FA2_OB];
    const u32 tb = na + (w - ga) * per, tn = tb < ntot ? (ntot - tb < per ? ntot - tb : per) : 0u;
    fa2_run(q, kc, vc, pos0, n_head, n_kv, qs, T, 0, FA2_OB, tb, tn, ob);
  }
}

/* The Q8 copy of ie_attn_fa's output (fused into ie_attn_pfg, a separate
 * pass here: the parts of a head are in different workgroups). Workgroup y
 * = token, wave = block of 32, as ie_quant_q8. */
KERNEL ie_attn_fa_q8(const G float *out, G u8 *oq, u32 nb, u32 os, u32 oqs) {
  out = TOKC(out, os), oq = TOK(oq, oqs);
  const u32 b = wgid() * 8u + (tid() >> 5);
  if (b >= nb) return;
  quant_wave(out[b * 32u + lane()], b, oq, nb);
}

/* ------------------------------------------------------------------ argmax */

/* out[0] = the first index of the largest x. ng workgroups: workgroup g
 * scans i = g*NT + tid, step ng*NT, and writes its best (value, index) to
 * part[g]. The last workgroup to finish (atomic counter) combines the ng
 * partial results and sets the counter back to 0 for the next step.
 * Ties: the smaller index wins, as in the CPU backend. */
static LDS float am_v[8];
static LDS u32 am_i[8];
static LDS u32 am_last;
static inline int better(float v, u32 i, float bv, u32 bi) {
  return i != 0xFFFFFFFFu && (bi == 0xFFFFFFFFu || v > bv || (v == bv && i < bi));
}
static inline void wg_best(float *bv, u32 *bi) {
  float v = *bv;
  u32 i = *bi;
#pragma unroll
  for (u32 m = 16u; m > 0u; m >>= 1) {
    const float ov = shfl_xor_f(v, m);
    const u32 oi = (u32)__builtin_amdgcn_ds_bpermute((int)((lane() ^ m) * 4u), (int)i);
    if (better(ov, oi, v, i)) v = ov, i = oi;
  }
  if (lane() == 0u) am_v[tid() >> 5] = v, am_i[tid() >> 5] = i;
  lbarrier();
  v = am_v[0], i = am_i[0];
#pragma unroll
  for (u32 w = 1u; w < 8u; w++)
    if (better(am_v[w], am_i[w], v, i)) v = am_v[w], i = am_i[w];
  *bv = v, *bi = i;
  lbarrier();
}
/* out[0] = the first index of the largest x; out[1] (float bits) = its
 * softmax probability 1 / sum_i exp(x_i - max) (the MTP draft confidence).
 * part: 3 words per workgroup (max, index, sum of exp(x - max) over its
 * elements). The argmax itself is as before (the sums do not change it). */
KERNEL ie_argmax(const G float *x, u32 n, G u32 *out, G u32 *part, G u32 *count, u32 ng) {
  float bv = -__builtin_inff();
  u32 bi = 0xFFFFFFFFu;
  for (u32 i = wgid() * NT + tid(); i < n; i += ng * NT)
    if (better(x[i], i, bv, bi)) bv = x[i], bi = i;
  wg_best(&bv, &bi);
  float se = 0.0f;
  for (u32 i = wgid() * NT + tid(); i < n; i += ng * NT) se += __builtin_expf(x[i] - bv);
  se = wg_sum(se);
  if (tid() == 0u) {
    part[3u * wgid()] = __builtin_bit_cast(u32, bv);
    part[3u * wgid() + 1u] = bi;
    part[3u * wgid() + 2u] = __builtin_bit_cast(u32, se);
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
    am_last = __scoped_atomic_fetch_add(count, 1u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE) == ng - 1u;
  }
  barrier();
  if (!am_last) return;
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
  bv = -__builtin_inff(), bi = 0xFFFFFFFFu;
  for (u32 g = tid(); g < ng; g += NT) {
    const float v = __builtin_bit_cast(float, __scoped_atomic_load_n(&part[3u * g], __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE));
    const u32 i = __scoped_atomic_load_n(&part[3u * g + 1u], __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
    if (better(v, i, bv, bi)) bv = v, bi = i;
  }
  wg_best(&bv, &bi);
  float S = 0.0f;
  for (u32 g = tid(); g < ng; g += NT) {
    const float v = __builtin_bit_cast(float, __scoped_atomic_load_n(&part[3u * g], __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE));
    const float sg = __builtin_bit_cast(float, __scoped_atomic_load_n(&part[3u * g + 2u], __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE));
    if (sg > 0.0f) S += sg * __builtin_expf(v - bv);
  }
  S = wg_sum(S);
  if (tid() == 0u) {
    out[0] = bi;
    out[1] = __builtin_bit_cast(u32, 1.0f / S);
    *count = 0u;
  }
}

/* ------------------------------------------------------------ top K (sampling) */

/* The K largest logits of each row (K <= TK_MAX), for sampling: the host
 * then needs K (value, index) pairs instead of the whole row. Order: value
 * descending; equal values: the smaller index first (as the host's
 * selection). Two launches:
 *   ie_topk_part (grid ng x rows): workgroup g takes the indices
 *     [g cs, (g + 1) cs) of its row (cs <= TK_CS), keeps them in LDS and
 *     takes its K best one at a time (best of the workgroup, then removed);
 *   ie_topk_merge (grid rows): the ng K candidates of a row, the same way. */
#define TK_MAX 64u
#define TK_CS 4096u
static LDS float tk_v[TK_CS];
static LDS u32 tk_i[TK_CS];
static LDS float tk_wv[8];
static LDS u32 tk_wi[8], tk_wp[8];
/* (v, i) better than (bv, bi): larger value, or equal value and smaller index; i = ~0: none */
static inline int tk_better(float v, u32 i, float bv, u32 bi) {
  return i != 0xFFFFFFFFu && (bi == 0xFFFFFFFFu || v > bv || (v == bv && i < bi));
}
/* the best (value, index, LDS position) of the workgroup, in every thread */
static inline void tk_wg_best(float *bv, u32 *bi, u32 *bp) {
#pragma unroll
  for (u32 m = 16u; m > 0u; m >>= 1) {
    const float ov = shfl_xor_f(*bv, m);
    const u32 oi = (u32)__builtin_amdgcn_ds_bpermute((int)((lane() ^ m) * 4u), (int)*bi);
    const u32 op = (u32)__builtin_amdgcn_ds_bpermute((int)((lane() ^ m) * 4u), (int)*bp);
    if (tk_better(ov, oi, *bv, *bi)) *bv = ov, *bi = oi, *bp = op;
  }
  if (lane() == 0u) tk_wv[tid() >> 5] = *bv, tk_wi[tid() >> 5] = *bi, tk_wp[tid() >> 5] = *bp;
  lbarrier();
  float v = tk_wv[0];
  u32 i = tk_wi[0], p = tk_wp[0];
  for (u32 w = 1; w < 8u; w++)
    if (tk_better(tk_wv[w], tk_wi[w], v, i)) v = tk_wv[w], i = tk_wi[w], p = tk_wp[w];
  *bv = v, *bi = i, *bp = p;
}
/* the K best of the n (value, index) pairs in tk_v / tk_i, to ov / oi */
static inline void tk_select(u32 n, u32 K, G float *ov, G u32 *oi) {
  for (u32 k = 0; k < K; k++) {
    float bv = -__builtin_inff();
    u32 bi = 0xFFFFFFFFu, bp = 0u;
    for (u32 p = tid(); p < n; p += NT)
      if (tk_better(tk_v[p], tk_i[p], bv, bi)) bv = tk_v[p], bi = tk_i[p], bp = p;
    tk_wg_best(&bv, &bi, &bp);
    if (tid() == 0u) {
      ov[k] = bv, oi[k] = bi;
      if (bi != 0xFFFFFFFFu) tk_i[bp] = 0xFFFFFFFFu; /* taken */
    }
    lbarrier(); /* the removal is visible; tk_wv free again */
  }
}
KERNEL ie_topk_part(const G float *x, u32 n, u32 xs, u32 K, u32 cs, u32 ng, G float *cv, G u32 *ci) {
  const u32 r = tokid(), g = wgid();
  const G float *row = x + (unsigned long)r * xs;
  const u32 i0 = g * cs;
  for (u32 p = tid(); p < cs; p += NT) {
    const u32 i = i0 + p;
    tk_v[p] = i < n ? row[i] : -__builtin_inff();
    tk_i[p] = i < n ? i : 0xFFFFFFFFu;
  }
  lbarrier();
  tk_select(cs, K, cv + ((unsigned long)r * ng + g) * K, ci + ((unsigned long)r * ng + g) * K);
}
KERNEL ie_topk_merge(const G float *cv, const G u32 *ci, u32 nc, u32 K, G float *ov, G u32 *oi) {
  const u32 r = wgid();
  for (u32 p = tid(); p < nc; p += NT) tk_v[p] = cv[(unsigned long)r * nc + p], tk_i[p] = ci[(unsigned long)r * nc + p];
  lbarrier();
  tk_select(nc, K, ov + (unsigned long)r * K, oi + (unsigned long)r * K);
}

/* Top K with a threshold (the sampling path; same result and order as ie_topk_part + ie_topk_merge above, which take
 * K full passes over their segment). The row is cut into ng segments of cs values.
 *   ie_topk_max (grid ng x rows): the maximum of each segment, and resets the row's counters.
 *   ie_topk_sel (grid ng x rows): tau = the K-th largest of the ng segment maxima. At least K values are >= tau, so the
 *     K-th largest value of the row is >= tau, and every value of the answer is >= tau. Each workgroup appends the
 *     values >= tau of its segment (value, index) to the row's candidate list (a few dozen in practice). The last
 *     workgroup of the row to finish ranks the candidates (value descending, equal values smaller index first) and
 *     writes the first K. If more than TF_CAP values are >= tau (e.g. many equal logits) it writes the index 0xFFFFFFFF
 *     as the row's first index instead and the host takes the slow path for the run.
 * Candidate lists: cv / ci, TF_CAP entries per row; segment maxima smax and counters cnt / fin: 64 / 1 / 1 per row. */
#define TF_CAP 1024u
static LDS float tf_w[8];
static LDS float tf_wl[8];
static LDS float tf_m[64];
static LDS float tf_t;
static LDS u32 tf_last;
static LDS float tf_cv[TF_CAP];
static LDS u32 tf_ci[TF_CAP];
KERNEL ie_topk_max(const G float *x, u32 n, u32 xs, u32 cs, G float *smax, G u32 *cnt, G u32 *fin) {
  const u32 r = tokid(), g = wgid();
  const G float *row = x + (unsigned long)r * xs;
  const u32 i0 = g * cs;
  float m = -__builtin_inff(), l = 0.0f;
  for (u32 p = tid(); p < cs; p += NT) {
    const u32 i = i0 + p;
    if (i < n) {
      const float v = row[i];
      if (v > m) {
        l = l * __builtin_expf(m - v) + 1.0f;
        m = v;
      } else if (v > -__builtin_inff()) {
        l += __builtin_expf(v - m);
      }
    }
  }
  for (u32 s = 16u; s > 0u; s >>= 1) {
    const float om = shfl_xor_f(m, s), ol = shfl_xor_f(l, s);
    if (om > m) {
      l = l * __builtin_expf(m - om) + ol;
      m = om;
    } else if (m > -__builtin_inff()) {
      l += ol * __builtin_expf(om - m);
    }
  }
  if (lane() == 0u) tf_w[tid() >> 5] = m, tf_wl[tid() >> 5] = l;
  lbarrier();
  if (tid() == 0u) {
    float t = tf_w[0], tl = tf_wl[0];
    for (u32 w = 1; w < 8u; w++) {
      const float wm = tf_w[w], wl = tf_wl[w];
      if (wm > t) {
        tl = tl * __builtin_expf(t - wm) + wl;
        t = wm;
      } else if (t > -__builtin_inff()) {
        tl += wl * __builtin_expf(wm - t);
      }
    }
    smax[r * 64u + g] = t;
    smax[1024u + r * 64u + g] = tl;
    if (g == 0u) cnt[r] = 0u, fin[r] = 0u;
  }
}
KERNEL ie_topk_sel(const G float *x, u32 n, u32 xs, u32 K, u32 cs, u32 ng, const G float *smax, G float *cv, G u32 *ci,
                   G u32 *cnt, G u32 *fin, G float *ov, G u32 *oi) {
  const u32 r = tokid(), g = wgid();
  if (tid() < 64u) tf_m[tid()] = tid() < ng ? smax[r * 64u + tid()] : -__builtin_inff();
  if (tid() == 0u) tf_t = -__builtin_inff(); /* K > ng: everything is a candidate (the host does not launch this) */
  lbarrier();
  if (tid() < ng) {
    const float v = tf_m[tid()];
    u32 rank = 0;
    for (u32 u = 0; u < ng; u++) rank += (tf_m[u] > v) | ((tf_m[u] == v) & (u < tid()));
    if (rank + 1u == K) tf_t = v;
  }
  lbarrier();
  const float tau = tf_t;
  const G float *row = x + (unsigned long)r * xs;
  const u32 i0 = g * cs;
  float v[16]; /* cs <= 4096 */
#pragma unroll
  for (u32 k = 0; k < 16u; k++) {
    const u32 p = tid() + k * NT;
    v[k] = p < cs && i0 + p < n ? row[i0 + p] : -__builtin_inff();
  }
#pragma unroll
  for (u32 k = 0; k < 16u; k++) {
    const u32 p = tid() + k * NT;
    if (v[k] >= tau && p < cs && i0 + p < n) {
      const u32 pos = __scoped_atomic_fetch_add(cnt + r, 1u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
      if (pos < TF_CAP) cv[(unsigned long)r * TF_CAP + pos] = v[k], ci[(unsigned long)r * TF_CAP + pos] = i0 + p;
    }
  }
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
  __builtin_amdgcn_s_barrier();
  if (tid() == 0u) tf_last = __scoped_atomic_fetch_add(fin + r, 1u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE) == ng - 1u;
  barrier();
  if (!tf_last) return;
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
  if (tid() == 0u) {
    float rm = -__builtin_inff(), rl = 0.0f;
    for (u32 u = 0; u < ng; u++) {
      const float um = tf_m[u], ul = smax[1024u + r * 64u + u];
      if (um > rm) {
        rl = rl * __builtin_expf(rm - um) + ul;
        rm = um;
      } else if (rm > -__builtin_inff()) {
        rl += ul * __builtin_expf(um - rm);
      }
    }
    ((G float *)smax)[2048u + r] = rl > 0.0f ? rm + __builtin_logf(rl) : -__builtin_inff();
  }
  const u32 c = __scoped_atomic_load_n(cnt + r, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
  if (c > TF_CAP) {
    if (tid() == 0u) oi[(unsigned long)r * K] = 0xFFFFFFFFu;
    return;
  }
  for (u32 j = tid(); j < c; j += NT) tf_cv[j] = cv[(unsigned long)r * TF_CAP + j], tf_ci[j] = ci[(unsigned long)r * TF_CAP + j];
  lbarrier();
  for (u32 j = tid(); j < c; j += NT) {
    const float a = tf_cv[j];
    const u32 ai = tf_ci[j];
    u32 rank = 0;
    for (u32 u = 0; u < c; u++) rank += (tf_cv[u] > a) | ((tf_cv[u] == a) & (tf_ci[u] < ai));
    if (rank < K) ov[(unsigned long)r * K + rank] = a, oi[(unsigned long)r * K + rank] = ai;
  }
  if (c < K && tid() < K - c) ov[(unsigned long)r * K + c + tid()] = -__builtin_inff(), oi[(unsigned long)r * K + c + tid()] = 0xFFFFFFFFu;
}

/* ------------------------------------------------------------------ flint */
/* Recursive flint (src/model.h ARCH_FLINT): the weight kinds MAT_Q5K and
 * MAT_IQ4XS (core/ie_ext.h: tested, not proved), the MoE ops, and attention
 * with a sliding window (a KV ring) and learned sinks. One token per launch
 * (decode); the CPU backend (cpu.c) does the same arithmetic in the same
 * order (expf and the reductions round differently on the two). */

/* MAT_Q5K: as gemv_q4kq8_rows, with dq = ie_q5k_dot (q = 0..31). */
static inline void gemv_q5kq8_rows(u32 g, const G u32 *qw, const G u16 *qs, const G u8 *xq, G float *y, u32 rows,
                                   u32 nb, const G float *bias, const G float *res) {
#pragma clang fp contract(off)
  const u32 r = ie_gemv_row(g, tid() >> 5), l = lane();
  if (r < rows) {
    const G u32 *aw = (const G u32 *)xq;
    const G float *da = (const G float *)(xq + 32u * nb);
    const G u32 *asum = (const G u32 *)(xq + 36u * nb);
    const G u16 *smr = qs + ie_q4k_sm(r, 0u, nb);
    const G f16 *ddr = (const G f16 *)qs + ie_q4k_dd(rows, r, 0u, nb);
    const G u32 *hwr = qw + ie_q5k_hw(rows, r, 0u, nb);
    float acc = 0.0f;
    for (u32 t = 0; ie_lane_blk(l, t) < nb; t += GEMV_U) {
      u32x4 w4[GEMV_U], a0[GEMV_U], a1[GEMV_U];
      u32 hb[GEMV_U], sm[GEMV_U], as[GEMV_U];
      float dv[GEMV_U], mv[GEMV_U], dav[GEMV_U];
      int ok[GEMV_U];
      for (u32 k = 0; k < GEMV_U; k++) {
        ok[k] = ie_lane_blk(l, t + k) < nb;
        const u32 b = ok[k] ? ie_lane_blk(l, t + k) : ie_lane_blk(l, t);
        w4[k] = *(const G u32x4 *)(qw + ie_q4_dst_word(r, b, 0u, nb));
        hb[k] = hwr[b];
        a0[k] = *(const G u32x4 *)(aw + b * 8u);
        a1[k] = *(const G u32x4 *)(aw + b * 8u + 4u);
        sm[k] = smr[b];
        dv[k] = (float)ddr[(b >> 3) * 2u], mv[k] = (float)ddr[(b >> 3) * 2u + 1u];
        as[k] = asum[b], dav[k] = da[b];
      }
      for (u32 k = 0; k < GEMV_U; k++) {
        const u32 wq[4] = {w4[k].x, w4[k].y, w4[k].z, w4[k].w};
        const u32 av[8] = {a0[k].x, a0[k].y, a0[k].z, a0[k].w, a1[k].x, a1[k].y, a1[k].z, a1[k].w};
        const Mem qm = {wq}, am = {av};
        const int dq = (int)ie_q5k_dot(qm, 0u, hb[k], am, 0u);
        const float sc = dv[k] * (float)(sm[k] & 63u), mm = mv[k] * (float)(sm[k] >> 8);
        const float x = dav[k] * (float)(int)as[k];
        const float a1v = __builtin_fmaf(sc * (float)dq, dav[k], acc), a2 = __builtin_fmaf(-mm, x, a1v);
        acc = ok[k] ? a2 : acc;
      }
    }
    acc = wave_tree_f(acc);
    if (l == 0u) y[r] = epilogue(acc, r, bias, res);
  }
}
KERNEL ie_gemv_q5kq8(const G u32 *qw, const G u16 *qs, const G u8 *xq, G float *y, u32 rows, u32 nb,
                     const G float *bias, const G float *res, const G float *nw, G float *ny, G u8 *nq, float eps,
                     G u32 *count) {
  gemv_q5kq8_rows(wgid(), qw, qs, xq, y, rows, nb, bias, res);
  if (nw) gemv_norm_tail(y, rows, nw, ny, nq, eps, count);
}

/* MAT_IQ4XS: dq = ie_iq4_dot (the table values), acc = fma(d (ls - 32) dq, da, acc). */
static inline void gemv_iq4xsq8_rows(u32 g, const G u32 *qw, const G u16 *qs, const G u8 *xq, G float *y, u32 rows,
                                     u32 nb, const G float *bias, const G float *res) {
#pragma clang fp contract(off)
  const u32 r = ie_gemv_row(g, tid() >> 5), l = lane();
  if (r < rows) {
    const G u32 *aw = (const G u32 *)xq;
    const G float *da = (const G float *)(xq + 32u * nb);
    const G u16 *smr = qs + ie_q4k_sm(r, 0u, nb);
    const G f16 *ddr = (const G f16 *)qs + ie_q4k_dd(rows, r, 0u, nb);
    float acc = 0.0f;
    for (u32 t = 0; ie_lane_blk(l, t) < nb; t += GEMV_U) {
      u32x4 w4[GEMV_U], a0[GEMV_U], a1[GEMV_U];
      u32 sm[GEMV_U];
      float dv[GEMV_U], dav[GEMV_U];
      int ok[GEMV_U];
      for (u32 k = 0; k < GEMV_U; k++) {
        ok[k] = ie_lane_blk(l, t + k) < nb;
        const u32 b = ok[k] ? ie_lane_blk(l, t + k) : ie_lane_blk(l, t);
        w4[k] = *(const G u32x4 *)(qw + ie_q4_dst_word(r, b, 0u, nb));
        a0[k] = *(const G u32x4 *)(aw + b * 8u);
        a1[k] = *(const G u32x4 *)(aw + b * 8u + 4u);
        sm[k] = smr[b];
        dv[k] = (float)ddr[(b >> 3) * 2u];
        dav[k] = da[b];
      }
      for (u32 k = 0; k < GEMV_U; k++) {
        const u32 wq[4] = {w4[k].x, w4[k].y, w4[k].z, w4[k].w};
        const u32 av[8] = {a0[k].x, a0[k].y, a0[k].z, a0[k].w, a1[k].x, a1[k].y, a1[k].z, a1[k].w};
        const Mem qm = {wq}, am = {av};
        const int dq = (int)ie_iq4_dot(qm, 0u, am, 0u);
        const float sc = dv[k] * (float)((int)(sm[k] & 63u) - 32);
        const float a1v = __builtin_fmaf(sc * (float)dq, dav[k], acc);
        acc = ok[k] ? a1v : acc;
      }
    }
    acc = wave_tree_f(acc);
    if (l == 0u) y[r] = epilogue(acc, r, bias, res);
  }
}
KERNEL ie_gemv_iq4xsq8(const G u32 *qw, const G u16 *qs, const G u8 *xq, G float *y, u32 rows, u32 nb,
                       const G float *bias, const G float *res, const G float *nw, G float *ny, G u8 *nq, float eps,
                       G u32 *count) {
  gemv_iq4xsq8_rows(wgid(), qw, qs, xq, y, rows, nb, bias, res);
  if (nw) gemv_norm_tail(y, rows, nw, ny, nq, eps, count);
}

/* IQ4_XS for up to 8 tokens (verify runs): each weight block is read once;
 * token j's sum is formed as gemv_iq4xsq8_rows forms it (the same blocks per
 * lane in the same order, the same fma), so the result is bitwise the same.
 * Token j reads xq + j*xs and writes y + j*ys (bytes); res + j*rs. */
KERNEL ie_gemv_iq4xsq8_tr(const G u32 *qw, const G u16 *qs, const G u8 *xq, G float *y, u32 rows, u32 nb, u32 T,
                          const G float *bias, const G float *res, u32 xs, u32 ys, u32 rs) {
#pragma clang fp contract(off)
  const u32 r = ie_gemv_row(wgid(), (u32)__builtin_amdgcn_readfirstlane(tid() >> 5)), l = lane();
  if (r >= rows || T == 0u) return;
  const G u16 *smr = qs + ie_q4k_sm(r, 0u, nb);
  const G f16 *ddr = (const G f16 *)qs + ie_q4k_dd(rows, r, 0u, nb);
  float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  for (u32 t = 0; ie_lane_blk(l, t) < nb; t += GEMV_U) {
    for (u32 k = 0; k < GEMV_U; k++) {
      const int ok = ie_lane_blk(l, t + k) < nb;
      const u32 b = ok ? ie_lane_blk(l, t + k) : ie_lane_blk(l, t);
      const u32x4 w4 = *(const G u32x4 *)(qw + ie_q4_dst_word(r, b, 0u, nb));
      const u32 wq[4] = {w4.x, w4.y, w4.z, w4.w};
      const Mem qm = {wq};
      const float sc = (float)ddr[(b >> 3) * 2u] * (float)((int)(smr[b] & 63u) - 32);
#pragma clang loop unroll(full)
      for (u32 j = 0; j < 8u; j++) {
        if (j < T) {
          const G u8 *xj = xq + (unsigned long)j * xs;
          const G u32 *aw = (const G u32 *)xj;
          const u32x4 a0 = *(const G u32x4 *)(aw + b * 8u), a1 = *(const G u32x4 *)(aw + b * 8u + 4u);
          const u32 av[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
          const Mem am = {av};
          const int dq = (int)ie_iq4_dot(qm, 0u, am, 0u);
          const float a1v = __builtin_fmaf(sc * (float)dq, ((const G float *)(xj + 32u * nb))[b], acc[j]);
          acc[j] = ok ? a1v : acc[j];
        }
      }
    }
  }
#pragma clang loop unroll(full)
  for (u32 j = 0; j < 8u; j++) {
    if (j < T) {
      const float v = wave_tree_f(acc[j]);
      if (l == 0u)
        ((G float *)((G u8 *)y + (unsigned long)j * ys))[r] =
            epilogue(v, r, bias, res ? (const G float *)((const G u8 *)res + (unsigned long)j * rs) : res);
    }
  }
}

/* MAT_IQ4NL: Q4_0 nibble packing + f16 block scale qs[r * nb + b], signed weights from kvalues_iq4nl (ie_iq4_dot). */
static inline void gemv_iq4nlq8_rows(u32 g, const G u32 *qw, const G f16 *qs, const G u8 *xq, G float *y, u32 rows,
                                     u32 nb, const G float *bias, const G float *res) {
#pragma clang fp contract(off)
  const u32 r = ie_gemv_row(g, tid() >> 5), l = lane();
  if (r < rows) {
    const G u32 *aw = (const G u32 *)xq;
    const G float *da = (const G float *)(xq + 32u * nb);
    float acc = 0.0f;
    for (u32 t = 0; ie_lane_blk(l, t) < nb; t += GEMV_U) {
      u32x4 w4[GEMV_U], a0[GEMV_U], a1[GEMV_U];
      float sc[GEMV_U], dav[GEMV_U];
      int ok[GEMV_U];
      for (u32 k = 0; k < GEMV_U; k++) {
        ok[k] = ie_lane_blk(l, t + k) < nb;
        const u32 b = ok[k] ? ie_lane_blk(l, t + k) : ie_lane_blk(l, t);
        w4[k] = *(const G u32x4 *)(qw + ie_q4_dst_word(r, b, 0u, nb));
        a0[k] = *(const G u32x4 *)(aw + b * 8u);
        a1[k] = *(const G u32x4 *)(aw + b * 8u + 4u);
        sc[k] = (float)qs[ie_q4_dst_scale(r, b, nb)];
        dav[k] = da[b];
      }
      for (u32 k = 0; k < GEMV_U; k++) {
        const u32 wq[4] = {w4[k].x, w4[k].y, w4[k].z, w4[k].w};
        const u32 av[8] = {a0[k].x, a0[k].y, a0[k].z, a0[k].w, a1[k].x, a1[k].y, a1[k].z, a1[k].w};
        const Mem qm = {wq}, am = {av};
        const int dq = (int)ie_iq4_dot(qm, 0u, am, 0u);
        const float a1v = __builtin_fmaf(sc[k] * (float)dq, dav[k], acc);
        acc = ok[k] ? a1v : acc;
      }
    }
    acc = wave_tree_f(acc);
    if (l == 0u) y[r] = epilogue(acc, r, bias, res);
  }
}
KERNEL ie_gemv_iq4nlq8(const G u32 *qw, const G f16 *qs, const G u8 *xq, G float *y, u32 rows, u32 nb,
                       const G float *bias, const G float *res, const G float *nw, G float *ny, G u8 *nq, float eps,
                       G u32 *count) {
  gemv_iq4nlq8_rows(wgid(), qw, qs, xq, y, rows, nb, bias, res);
  if (nw) gemv_norm_tail(y, rows, nw, ny, nq, eps, count);
}
KERNEL ie_gemv_iq4nlq8_tr(const G u32 *qw, const G f16 *qs, const G u8 *xq, G float *y, u32 rows, u32 nb, u32 T,
                          const G float *bias, const G float *res, u32 xs, u32 ys, u32 rs) {
#pragma clang fp contract(off)
  const u32 r = ie_gemv_row(wgid(), (u32)__builtin_amdgcn_readfirstlane(tid() >> 5)), l = lane();
  if (r >= rows || T == 0u) return;
  float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  for (u32 t = 0; ie_lane_blk(l, t) < nb; t += GEMV_U) {
    for (u32 k = 0; k < GEMV_U; k++) {
      const int ok = ie_lane_blk(l, t + k) < nb;
      const u32 b = ok ? ie_lane_blk(l, t + k) : ie_lane_blk(l, t);
      const u32x4 w4 = *(const G u32x4 *)(qw + ie_q4_dst_word(r, b, 0u, nb));
      const u32 wq[4] = {w4.x, w4.y, w4.z, w4.w};
      const Mem qm = {wq};
      const float sc = (float)qs[ie_q4_dst_scale(r, b, nb)];
#pragma clang loop unroll(full)
      for (u32 j = 0; j < 8u; j++) {
        if (j < T) {
          const G u8 *xj = xq + (unsigned long)j * xs;
          const G u32 *aw = (const G u32 *)xj;
          const u32x4 a0 = *(const G u32x4 *)(aw + b * 8u), a1 = *(const G u32x4 *)(aw + b * 8u + 4u);
          const u32 av[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
          const Mem am = {av};
          const int dq = (int)ie_iq4_dot(qm, 0u, am, 0u);
          const float a1v = __builtin_fmaf(sc * (float)dq, ((const G float *)(xj + 32u * nb))[b], acc[j]);
          acc[j] = ok ? a1v : acc[j];
        }
      }
    }
  }
#pragma clang loop unroll(full)
  for (u32 j = 0; j < 8u; j++) {
    if (j < T) {
      const float v = wave_tree_f(acc[j]);
      if (l == 0u)
        ((G float *)((G u8 *)y + (unsigned long)j * ys))[r] =
            epilogue(v, r, bias, res ? (const G float *)((const G u8 *)res + (unsigned long)j * rs) : res);
    }
  }
}

/* MAT_RAWQ: the raw GGUF 256-weight blocks (kernels/ie_iqraw.inc) against
 * the Q8 activations. Lane l of the row's wave takes the 32-weight sub-blocks
 * l, l + 32, ... of the row, so all 32 lanes are busy at any row width (a
 * 5120-column row has 160 sub-blocks: five per lane, against twenty blocks on
 * twenty lanes before); then the wave tree sums the lanes. */
/* The sub-block loop unrolled per type, so a lane's next sub-blocks are
 * loaded while it works on this one (the order of the sum is unchanged: the
 * output is bitwise the same). Separate launches (full occupancy, measured
 * with tools/raw_gemv_bench.py on Saluki's shapes): 4 helps iq2xxs/iq2xs by
 * 15-30%, 2-3 the others by a few percent; q2k and iq1m are ALU bound. In the
 * megakernel (6 waves per SIMD, one 192-VGPR frame; measured with its
 * IE_MK_TRACE time per kernel) only iq2xxs at 4 (-17%) and iq1s at 5 (-12%)
 * gain: the other types got 9-45% slower unrolled there. */
static inline u32 gemv_rawq_unroll(u32 type) {
  switch (type) {
#ifdef IE_MEGA
    case IE_RQ_IQ2_XXS: return 4u;
    case IE_RQ_IQ1_S: return 5u;
#else
    case IE_RQ_Q2_K: return 3u;
    case IE_RQ_IQ2_XXS: return 4u;
    case IE_RQ_IQ2_XS: return 4u;
    case IE_RQ_IQ3_XXS: return 3u;
    case IE_RQ_IQ1_S: return 4u;
    case IE_RQ_IQ1_M: return 4u;
    case IE_RQ_IQ3_S: return 4u;
    case IE_RQ_IQ2_S: return 3u;
#endif
    default: return 1u;
  }
}
#define IE_PRAGMA(x) _Pragma(#x)
#ifdef IE_MEGA
#define RAWQ_LOOP(U)                                                     \
  IE_PRAGMA(clang loop unroll_count(U))                                  \
  for (u32 b = l; b < nb; b += 32u) {                                    \
    acc += ie_rq_dot_row(type, row, xq, nb, b);                          \
  }
static inline void gemv_rawq_rows(u32 g, const G u8 *q, const G u8 *xq, G float *y, u32 rows, u32 nb, u32 type,
                                  const G float *bias, const G float *res) {
  const u32 wv = (u32)__builtin_amdgcn_readfirstlane(tid() >> 5);
  const u32 r = ie_gemv_row(g, wv), l = lane();
  if (r < rows) {
    const u32 mb = nb / 8u, bs = ie_rq_bs(type);
    const G u8 *row = q + (unsigned long)r * mb * bs;
    float acc = 0.0f;
    switch (gemv_rawq_unroll(type)) { /* a constant in each typed kernel */
      case 2u: RAWQ_LOOP(2) break;
      case 3u: RAWQ_LOOP(3) break;
      case 4u: RAWQ_LOOP(4) break;
      case 5u: RAWQ_LOOP(5) break;
      default:
        for (u32 b = l; b < nb; b += 32u) acc += ie_rq_dot_row(type, row, xq, nb, b);
    }
    acc = wave_tree_f(acc);
    if (l == 0u) y[r] = epilogue(acc, r, bias, res);
  }
}
#else
LDS static ie_rq_u64 rq1_lds[2048];
static inline __attribute__((always_inline)) const G u8 *rq_uniform(const G u8 *p) {
  const unsigned long v = (unsigned long)p;
  const u32 lo = (u32)__builtin_amdgcn_readfirstlane((u32)v), hi = (u32)__builtin_amdgcn_readfirstlane((u32)(v >> 32u));
  return (const G u8 *)(((unsigned long)hi << 32u) | (unsigned long)lo);
}
#define RAWQ_LOOP(U)                                                     \
  IE_PRAGMA(clang loop unroll_count(U))                                  \
  for (u32 b = l; b < nb; b += 32u) {                                    \
    acc += ie_rq_dot_row_lds(type, row, xq, nb, b, rq1_lds);             \
  }
static inline void gemv_rawq_rows(u32 g, const G u8 *q, const G u8 *xq, G float *y, u32 rows, u32 nb, u32 type,
                                  const G float *bias, const G float *res) {
  switch (type) {
    case IE_RQ_IQ2_XXS:
      rq1_lds[tid()] = ie_rq_iq2xxs_grid[tid()];
      if (tid() < 128u) rq1_lds[256u + tid()] = ie_rq_ksigns64[tid()];
      lbarrier();
      break;
    case IE_RQ_IQ2_XS:
      for (u32 i = tid(); i < 512u; i += NT) rq1_lds[i] = ie_rq_iq2xs_grid[i];
      if (tid() < 128u) rq1_lds[512u + tid()] = ie_rq_ksigns64[tid()];
      lbarrier();
      break;
    case IE_RQ_IQ2_S:
      for (u32 i = tid(); i < 1024u; i += NT) rq1_lds[i] = ie_rq_iq2s_grid[i];
      lbarrier();
      break;
    case IE_RQ_IQ3_XXS:
      ((LDSP u32 *)rq1_lds)[tid()] = ie_rq_iq3xxs_grid[tid()];
      if (tid() < 128u) rq1_lds[128u + tid()] = ie_rq_ksigns64[tid()];
      lbarrier();
      break;
    case IE_RQ_IQ3_S:
      for (u32 i = tid(); i < 512u; i += NT) ((LDSP u32 *)rq1_lds)[i] = ie_rq_iq3s_grid[i];
      lbarrier();
      break;
    case IE_RQ_IQ1_S:
    case IE_RQ_IQ1_M:
      for (u32 i = tid(); i < 2048u; i += NT) rq1_lds[i] = ie_rq_iq1s_grid[i];
      lbarrier();
      break;
    default: break;
  }
  const u32 wv = (u32)__builtin_amdgcn_readfirstlane(tid() >> 5);
  const u32 r = ie_gemv_row(g, wv), l = lane();
  if (r < rows) {
    const u32 mb = nb / 8u, bs = ie_rq_bs(type);
    const G u8 *row = rq_uniform(q + (unsigned long)r * mb * bs);
    xq = rq_uniform(xq);
    float acc = 0.0f;
    switch (gemv_rawq_unroll(type)) { /* a constant in each typed kernel */
      case 2u: RAWQ_LOOP(2) break;
      case 3u: RAWQ_LOOP(3) break;
      case 4u: RAWQ_LOOP(4) break;
      case 5u: RAWQ_LOOP(5) break;
      default:
        for (u32 b = l; b < nb; b += 32u) acc += ie_rq_dot_row_lds(type, row, xq, nb, b, rq1_lds);
    }
    acc = wave_tree_f(acc);
    if (l == 0u) y[r] = epilogue(acc, r, bias, res);
  }
}
#endif
/* One kernel per ggml type: with the type a compile-time constant the switch
 * in ie_rq_dot folds away, so each kernel carries only its own format's code.
 * That matters for the megakernel, where every body sits in one launch: a
 * single generic kernel costs 136 VGPR and pushed ie_mk to 248 VGPR with
 * spills; seven typed ones cost whatever the largest format needs. The type
 * argument stays (and is ignored) so the host's launch layout is unchanged. */
KERNEL_LOOP ie_gemv_raw_q2k(const G u8 *q, const G u8 *xq, G float *y, u32 rows, u32 nb, u32 type,
                            const G float *bias, const G float *res, const G float *nw, G float *ny, G u8 *nq,
                            float eps, G u32 *count, u32 xs, u32 ys, u32 rs) {
  (void)type;
  const G u8 *x = TOKC(xq, xs);
  G float *yy = TOK(y, ys);
  const G float *rr = res ? (const G float *)((const G u8 *)res + (unsigned long)tokid() * rs) : res;
  gemv_rawq_rows(wgid(), q, x, yy, rows, nb, IE_RQ_Q2_K, bias, rr);
  if (nw) gemv_norm_tail(yy, rows, nw, ny, nq, eps, count);
}
KERNEL_LOOP ie_gemv_raw_iq2xxs(const G u8 *q, const G u8 *xq, G float *y, u32 rows, u32 nb, u32 type,
                            const G float *bias, const G float *res, const G float *nw, G float *ny, G u8 *nq,
                            float eps, G u32 *count, u32 xs, u32 ys, u32 rs) {
  (void)type;
  const G u8 *x = TOKC(xq, xs);
  G float *yy = TOK(y, ys);
  const G float *rr = res ? (const G float *)((const G u8 *)res + (unsigned long)tokid() * rs) : res;
  gemv_rawq_rows(wgid(), q, x, yy, rows, nb, IE_RQ_IQ2_XXS, bias, rr);
  if (nw) gemv_norm_tail(yy, rows, nw, ny, nq, eps, count);
}
KERNEL_LOOP ie_gemv_raw_iq2xs(const G u8 *q, const G u8 *xq, G float *y, u32 rows, u32 nb, u32 type,
                            const G float *bias, const G float *res, const G float *nw, G float *ny, G u8 *nq,
                            float eps, G u32 *count, u32 xs, u32 ys, u32 rs) {
  (void)type;
  const G u8 *x = TOKC(xq, xs);
  G float *yy = TOK(y, ys);
  const G float *rr = res ? (const G float *)((const G u8 *)res + (unsigned long)tokid() * rs) : res;
  gemv_rawq_rows(wgid(), q, x, yy, rows, nb, IE_RQ_IQ2_XS, bias, rr);
  if (nw) gemv_norm_tail(yy, rows, nw, ny, nq, eps, count);
}
KERNEL_LOOP ie_gemv_raw_iq3xxs(const G u8 *q, const G u8 *xq, G float *y, u32 rows, u32 nb, u32 type,
                            const G float *bias, const G float *res, const G float *nw, G float *ny, G u8 *nq,
                            float eps, G u32 *count, u32 xs, u32 ys, u32 rs) {
  (void)type;
  const G u8 *x = TOKC(xq, xs);
  G float *yy = TOK(y, ys);
  const G float *rr = res ? (const G float *)((const G u8 *)res + (unsigned long)tokid() * rs) : res;
  gemv_rawq_rows(wgid(), q, x, yy, rows, nb, IE_RQ_IQ3_XXS, bias, rr);
  if (nw) gemv_norm_tail(yy, rows, nw, ny, nq, eps, count);
}
KERNEL_LOOP ie_gemv_raw_iq1s(const G u8 *q, const G u8 *xq, G float *y, u32 rows, u32 nb, u32 type,
                            const G float *bias, const G float *res, const G float *nw, G float *ny, G u8 *nq,
                            float eps, G u32 *count, u32 xs, u32 ys, u32 rs) {
  (void)type;
  const G u8 *x = TOKC(xq, xs);
  G float *yy = TOK(y, ys);
  const G float *rr = res ? (const G float *)((const G u8 *)res + (unsigned long)tokid() * rs) : res;
  gemv_rawq_rows(wgid(), q, x, yy, rows, nb, IE_RQ_IQ1_S, bias, rr);
  if (nw) gemv_norm_tail(yy, rows, nw, ny, nq, eps, count);
}
KERNEL_LOOP ie_gemv_raw_iq2s(const G u8 *q, const G u8 *xq, G float *y, u32 rows, u32 nb, u32 type,
                            const G float *bias, const G float *res, const G float *nw, G float *ny, G u8 *nq,
                            float eps, G u32 *count, u32 xs, u32 ys, u32 rs) {
  (void)type;
  const G u8 *x = TOKC(xq, xs);
  G float *yy = TOK(y, ys);
  const G float *rr = res ? (const G float *)((const G u8 *)res + (unsigned long)tokid() * rs) : res;
  gemv_rawq_rows(wgid(), q, x, yy, rows, nb, IE_RQ_IQ2_S, bias, rr);
  if (nw) gemv_norm_tail(yy, rows, nw, ny, nq, eps, count);
}
KERNEL_LOOP ie_gemv_raw_iq1m(const G u8 *q, const G u8 *xq, G float *y, u32 rows, u32 nb, u32 type,
                            const G float *bias, const G float *res, const G float *nw, G float *ny, G u8 *nq,
                            float eps, G u32 *count, u32 xs, u32 ys, u32 rs) {
  (void)type;
  const G u8 *x = TOKC(xq, xs);
  G float *yy = TOK(y, ys);
  const G float *rr = res ? (const G float *)((const G u8 *)res + (unsigned long)tokid() * rs) : res;
  gemv_rawq_rows(wgid(), q, x, yy, rows, nb, IE_RQ_IQ1_M, bias, rr);
  if (nw) gemv_norm_tail(yy, rows, nw, ny, nq, eps, count);
}

/* The GEMVs of the chosen experts, one launch: grid x = the row groups of
 * one expert, grid y = slot s < K. Expert e = route[s]; its arrays start at
 * e qwn words, e qsn entries; input xq + s astr, output y + s bstr (bytes).
 * kind: MAT_Q8 (2), MAT_Q4K (3), MAT_Q6K (4), MAT_Q5K (5), MAT_IQ4XS (6) (src/model.h). */
/* The sum of the 16 lanes of each half of a wave (lanes 0 and 16 hold it):
 * the steps 2 to 5 of wave_tree_f (shuffle down 8, 4, 2, 1 inside each row
 * of 16). With the other half zero, wave_tree_f gives the same value. */
static inline float half_tree_f(float v) {
  v += I2F(shl_i(F2I(v), 8));
  v += I2F(shl_i(F2I(v), 4));
  v += I2F(shl_i(F2I(v), 2));
  v += I2F(shl_i(F2I(v), 1));
  return v;
}
/* gexp_block's arithmetic with the activation words av, scale da and sum asb of block b */
/* the expert weights as nontemporal loads (gfx11: no MALL allocation, see GX_WLD) */
#define GE_WLD(p) __builtin_nontemporal_load((const G u32x4 *)(p))
static inline float gexp_dot(float acc, u32 kind, const G u32 *qw, const G u16 *qs, u32 rows, u32 nb, u32 r, u32 b,
                             const u32 av[8], float da, u32 asb) {
#pragma clang fp contract(off)
  const Mem am = {av};
  if (kind == 2u || kind == IE_KIND_Q8T) {
    const u32 bi = kind == IE_KIND_Q8T ? ie_q8t_blk(r, b, nb) : ie_q8_dst_scale(r, b, nb);
    const G u32 *wp = qw + bi * 8u;
    const u32x4 w0 = GE_WLD(wp), w1 = GE_WLD(wp + 4u);
    const u32 wq[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
    const Mem qm = {wq};
    const float sc = (float)((const G f16 *)qs)[bi] * da;
    return acc + sc * (float)(int)ie_q8q8_block(qm, 0u, am, 0u);
  }
  const u32x4 w4 = *(const G u32x4 *)(qw + ie_q4_dst_word(r, b, 0u, nb));
  const u32 wq[4] = {w4.x, w4.y, w4.z, w4.w};
  const Mem qm = {wq};
  if (kind == 0u) { /* MAT_Q4 */
    const int dot = (int)ie_q4q8_block(qm, 0u, am, 0u, asb);
    const float sc = (float)((const G f16 *)qs)[ie_q4_dst_scale(r, b, nb)] * da;
    return acc + sc * (float)dot;
  }
  if (kind == 8u) { /* MAT_IQ4NL */
    const int dq = (int)ie_iq4_dot(qm, 0u, am, 0u);
    const float sc = (float)((const G f16 *)qs)[ie_q4_dst_scale(r, b, nb)];
    return __builtin_fmaf(sc * (float)dq, da, acc);
  }
  if (kind == 4u) {
    const u32 hb = ie_q6k_hw(rows, r, b, 0u, nb), hq[2] = {qw[hb], qw[hb + 1u]};
    const Mem hm = {hq};
    const int d0 = (int)ie_q6k_dots(qm, 0u, hm, 0u, am, 0u, 0u), d1 = (int)ie_q6k_dots(qm, 0u, hm, 1u, am, 0u, 1u);
    const u32 sc = qs[ie_q6k_sc(r, b, nb)];
    const float dv = (float)((const G f16 *)qs)[ie_q6k_d(rows, r, b, nb)];
    const float s0 = dv * (float)(int)(signed char)(sc & 255u), s1 = dv * (float)(int)(signed char)(sc >> 8);
    return __builtin_fmaf(__builtin_fmaf(s1, (float)d1, s0 * (float)d0), da, acc);
  }
  const u32 sm = qs[ie_q4k_sm(r, b, nb)];
  const float dv = (float)((const G f16 *)qs)[ie_q4k_dd(rows, r, b, nb)];
  if (kind == 6u) { /* IQ4_XS */
    const int dq = (int)ie_iq4_dot(qm, 0u, am, 0u);
    const float sc = dv * (float)((int)(sm & 63u) - 32);
    return __builtin_fmaf(sc * (float)dq, da, acc);
  }
  /* Q4_K (3), Q5_K (5) */
  const int dq = kind == 5u ? (int)ie_q5k_dot(qm, 0u, qw[ie_q5k_hw(rows, r, b, nb)], am, 0u) : (int)ie_q4k_dot(qm, 0u, am, 0u);
  const float mv = (float)((const G f16 *)qs)[ie_q4k_dd(rows, r, b, nb) + 1u];
  const float sc = dv * (float)(sm & 63u), mm = mv * (float)(sm >> 8);
  const float xa = da * (float)(int)asb;
  return __builtin_fmaf(-mm, xa, __builtin_fmaf(sc * (float)dq, da, acc));
}
/* acc after block b of row r of an expert matrix of the given kind against
 * the Q8 activations x, in the arithmetic and order of the row functions. */
static inline float gexp_block(float acc, u32 kind, const G u32 *qw, const G u16 *qs, const G u8 *x, u32 rows, u32 nb, u32 r, u32 b) {
  const G u32 *aw = (const G u32 *)x;
  const float da = ((const G float *)(x + 32u * nb))[b];
  const u32x4 a0 = *(const G u32x4 *)(aw + b * 8u), a1 = *(const G u32x4 *)(aw + b * 8u + 4u);
  const u32 av[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
  const u32 asb = (kind == 0u || kind == 3u || kind == 5u) ? ((const G u32 *)(x + 36u * nb))[b] : 0u;
  return gexp_dot(acc, kind, qw, qs, rows, nb, r, b, av, da, asb);
}
/* the same, the activations in LDS */
static inline float gexp_block_l(float acc, u32 kind, const G u32 *qw, const G u16 *qs, const LDSP u8 *x, u32 rows, u32 nb, u32 r, u32 b) {
  const LDSP u32 *aw = (const LDSP u32 *)x;
  const float da = ((const LDSP float *)(x + 32u * nb))[b];
  const u32x4 a0 = *(const LDSP u32x4 *)(aw + b * 8u), a1 = *(const LDSP u32x4 *)(aw + b * 8u + 4u);
  const u32 av[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
  const u32 asb = (kind == 0u || kind == 3u || kind == 5u) ? ((const LDSP u32 *)(x + 36u * nb))[b] : 0u;
  return gexp_dot(acc, kind, qw, qs, rows, nb, r, b, av, da, asb);
}

/* nb <= 16 (the expert down matrices: 512 columns): two rows per wave, one
 * per half (lane & 15: the block); 16 rows per workgroup. Each row's value
 * is that of the row functions (one block per lane, the same tree). */
static inline void gexp_half_rows(u32 g, u32 kind, const G u32 *qw, const G u16 *qs, const G u8 *x, G float *y, u32 rows, u32 nb) {
  const u32 l = lane(), r = (g * 8u + (tid() >> 5)) * 2u + (l >> 4), b = l & 15u;
  float v = 0.0f;
  if (r < rows && b < nb) v = gexp_block(0.0f, kind, qw, qs, x, rows, nb, r, b);
  v = half_tree_f(v);
  if ((l & 15u) == 0u && r < rows) y[r] = v;
}

/* 16 < nb <= 64 (the expert gate/up matrices: 2048 columns): two rows per
 * wave (16 per workgroup), lane l the blocks l, l + 32 of both; each row's
 * value as the row functions (the same terms, order and tree). */
static inline void gexp_two_rows(u32 g, u32 kind, const G u32 *qw, const G u16 *qs, const G u8 *x, G float *y, u32 rows, u32 nb) {
  const u32 l = lane(), r0 = (g * 8u + (tid() >> 5)) * 2u;
  if (r0 >= rows) return;
  const u32 r1 = r0 + 1u < rows ? r0 + 1u : r0;
  float a0 = 0.0f, a1 = 0.0f;
  for (u32 t = 0; t < 2u; t++) {
    const u32 b = ie_lane_blk(l, t);
    if (b < nb) {
      a0 = gexp_block(a0, kind, qw, qs, x, rows, nb, r0, b);
      a1 = gexp_block(a1, kind, qw, qs, x, rows, nb, r1, b);
    }
  }
  a0 = wave_tree_f(a0), a1 = wave_tree_f(a1);
  if (l == 0u) {
    y[r0] = a0;
    if (r0 + 1u < rows) y[r0 + 1u] = a1;
  }
}

KERNEL ie_gexp(const G u32 *qw, const G u16 *qs, const G u8 *xq, G float *y, u32 rows, u32 nb, const G u32 *route, u32 qwn,
               u32 qsn, u32 astr, u32 bstr, u32 kind, u32 two_off) {
  const u32 s = tokid(), e = route[s];
  const G u32 *w = qw + (unsigned long)e * qwn;
  const G u16 *q = qs + (unsigned long)e * qsn;
  const G u8 *x = xq + (unsigned long)s * astr;
  G float *o = (G float *)((G u8 *)y + (unsigned long)s * bstr);
  if (nb <= 16u) gexp_half_rows(wgid(), kind, w, q, x, o, rows, nb);
  else if (nb <= 64u && !two_off) gexp_two_rows(wgid(), kind, w, q, x, o, rows, nb);
  else if (kind == 0u) gemv_q4q8_rows(wgid(), w, (const G f16 *)q, x, o, rows, nb, 0, 0);
  else if (kind == 2u) gemv_q8q8_rows(wgid(), w, (const G f16 *)q, x, o, rows, nb, 0, 0);
  else if (kind == IE_KIND_Q8T) gemv_q8q8_rows_t(wgid(), w, (const G f16 *)q, x, o, rows, nb, 0, 0, 1u);
  else if (kind == 3u) gemv_q4kq8_rows(wgid(), w, q, x, o, rows, nb, 0, 0);
  else if (kind == 4u) gemv_q6kq8_rows(wgid(), w, q, x, o, rows, nb, 0, 0);
  else if (kind == 5u) gemv_q5kq8_rows(wgid(), w, q, x, o, rows, nb, 0, 0);
  else if (kind == 8u) gemv_iq4nlq8_rows(wgid(), w, (const G f16 *)q, x, o, rows, nb, 0, 0);
  else gemv_iq4xsq8_rows(wgid(), w, q, x, o, rows, nb, 0, 0);
}

/* Decode MoE fusions (src/hip.c qwen4_moe_fuse): the expert GEMV of ie_gexp, then, in the last workgroup of each
 * block, the element-wise op that follows it, so the results are bitwise the separate kernels'. moe_arrive: every
 * thread calls it after its rows are written; the workgroup that brings the block's counter to n returns 1 (with its
 * view of the other workgroups' rows) and sets the counter back to 0 for the next launch. */
static LDS u32 moe_last;
static inline int moe_arrive(G u32 *count, u32 n) {
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
  barrier();
  if (tid() == 0u) moe_last = __scoped_atomic_fetch_add(count, 1u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE) == n - 1u;
  barrier();
  if (!moe_last) return 0;
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
  if (tid() == 0u) *count = 0u;
  return 1;
}
/* ie_swiglu's value (cl = 0) */
static inline __attribute__((always_inline)) float moe_swiglu_v(float g, float u) {
  return g / (1.0f + __builtin_expf(-g)) * u;
}
/* Expert gate/up GEMV (rows: eff gate, then eff up; 16 < nb) + ie_swiglu: grid (2 eff / 8, K), workgroup g the rows
 * 8 g .. of slot tokid() as ie_gexp (gemv_q8q8_rows_t); the last of the 8 workgroups of a 32-output block j (4 gate,
 * 4 up) writes v = swiglu over the gate values (ie_swiglu's a) and quant_wave's Q8 copy into mq. cnt: K eff / 32. */
KERNEL ie_gexp_gul(const G u32 *qw, const G u16 *qs, const G u8 *xq, G float *y, u32 eff, u32 nb, const G u32 *route,
                   u32 qwn, u32 qsn, u32 gstr, G u8 *mq, u32 qstr, G u32 *cnt) {
  const u32 s = tokid(), e = route[s], r0 = wgid() * 8u, j = (r0 < eff ? r0 : r0 - eff) >> 5;
  G float *o = (G float *)((G u8 *)y + (unsigned long)s * gstr);
  gemv_q8q8_rows_t(wgid(), qw + (unsigned long)e * qwn, (const G f16 *)(qs + (unsigned long)e * qsn), xq, o, 2u * eff, nb,
                   0, 0, 1u);
  if (!moe_arrive(cnt + s * (eff >> 5) + j, 8u)) return;
  if (tid() < 32u) {
    const u32 i = 32u * j + tid();
    const float v = moe_swiglu_v(o[i], o[eff + i]);
    o[i] = v;
    quant_wave(v, j, mq + (unsigned long)s * qstr, eff >> 5);
  }
}
/* Expert down GEMV (nb <= 16) + ie_moe_sum: grid (rows / 16, K), workgroup g the rows 16 g .. of slot tokid() as
 * ie_gexp (gexp_half_rows) into y (slot k at k rows); the last of the K slots sums the block as ie_moe_sum: fmaf over
 * k in order, then res + acc. route: K experts, then K weights. cnt: rows / 16. */

/* decode-mk: Zero-gate/up-mixing 256-WG temporal 4-row/wave (128B full cache line/lane) T=1 expert gate/up + SwiGLU.
 * Grid (2 * eff / 32, K) = (32, 8) = 256 WGs: WGs 0..eff/32-1 are gate-only, WGs eff/32..2*eff/32-1 are up-only.
 * Temporal 8x b128 + f16x4 preserves MALL hits from ie_pf_run; 4x fewer atomics (256 vs 1024); 0-ULP BITWISE EXACT! */
typedef _Float16 gx_r4t_h4 __attribute__((ext_vector_type(4)));

KERNEL ie_gexp_gul_r4t(const G u32 *qw, const G u16 *qs, const G u8 *xq, G float *y, u32 eff, u32 nb,
                       const G u32 *route, u32 qwn, u32 qsn, u32 gstr, G u8 *mq, u32 qstr, G u32 *cnt) {
#pragma clang fp contract(off)
  const u32 s = tokid(), g = wgid(), wv = tid() >> 5, l = lane();
  const u32 e = route[s], nblk = eff >> 5;
  const u32 r0 = g * 32u + wv * 4u;
  const u32 j = (r0 < eff ? r0 : r0 - eff) >> 5;
  const G u32 *w = qw + (unsigned long)e * qwn;
  const G f16 *q = (const G f16 *)(qs + (unsigned long)e * qsn);
  const G u32 *aw = (const G u32 *)xq;
  const G float *da = (const G float *)(xq + 32u * nb);
  G float *o = (G float *)((G u8 *)y + (unsigned long)s * gstr);

  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
  for (u32 b = l; b < nb; b += 32u) {
    const u32 bi0 = ie_q8t_blk(r0, b, nb);
    const G u32 *wp = w + (unsigned long)bi0 * 8ul;
    const gx_r4t_h4 s4 = *(const G gx_r4t_h4 *)(q + bi0);
    const u32x4 w00 = *(const G u32x4 *)(wp);
    const u32x4 w01 = *(const G u32x4 *)(wp + 4u);
    const u32x4 w10 = *(const G u32x4 *)(wp + 8u);
    const u32x4 w11 = *(const G u32x4 *)(wp + 12u);
    const u32x4 w20 = *(const G u32x4 *)(wp + 16u);
    const u32x4 w21 = *(const G u32x4 *)(wp + 20u);
    const u32x4 w30 = *(const G u32x4 *)(wp + 24u);
    const u32x4 w31 = *(const G u32x4 *)(wp + 28u);
    const u32x4 x0 = *(const G u32x4 *)(aw + b * 8u);
    const u32x4 x1 = *(const G u32x4 *)(aw + b * 8u + 4u);
    const float dab = da[b];
    u32 d0 = ie_dot4_ss(0u, w00.x, x0.x), d1 = ie_dot4_ss(0u, w10.x, x0.x);
    u32 d2 = ie_dot4_ss(0u, w20.x, x0.x), d3 = ie_dot4_ss(0u, w30.x, x0.x);
    d0 = ie_dot4_ss(d0, w00.y, x0.y); d1 = ie_dot4_ss(d1, w10.y, x0.y);
    d2 = ie_dot4_ss(d2, w20.y, x0.y); d3 = ie_dot4_ss(d3, w30.y, x0.y);
    d0 = ie_dot4_ss(d0, w00.z, x0.z); d1 = ie_dot4_ss(d1, w10.z, x0.z);
    d2 = ie_dot4_ss(d2, w20.z, x0.z); d3 = ie_dot4_ss(d3, w30.z, x0.z);
    d0 = ie_dot4_ss(d0, w00.w, x0.w); d1 = ie_dot4_ss(d1, w10.w, x0.w);
    d2 = ie_dot4_ss(d2, w20.w, x0.w); d3 = ie_dot4_ss(d3, w30.w, x0.w);
    d0 = ie_dot4_ss(d0, w01.x, x1.x); d1 = ie_dot4_ss(d1, w11.x, x1.x);
    d2 = ie_dot4_ss(d2, w21.x, x1.x); d3 = ie_dot4_ss(d3, w31.x, x1.x);
    d0 = ie_dot4_ss(d0, w01.y, x1.y); d1 = ie_dot4_ss(d1, w11.y, x1.y);
    d2 = ie_dot4_ss(d2, w21.y, x1.y); d3 = ie_dot4_ss(d3, w31.y, x1.y);
    d0 = ie_dot4_ss(d0, w01.z, x1.z); d1 = ie_dot4_ss(d1, w11.z, x1.z);
    d2 = ie_dot4_ss(d2, w21.z, x1.z); d3 = ie_dot4_ss(d3, w31.z, x1.z);
    d0 = ie_dot4_ss(d0, w01.w, x1.w); d1 = ie_dot4_ss(d1, w11.w, x1.w);
    d2 = ie_dot4_ss(d2, w21.w, x1.w); d3 = ie_dot4_ss(d3, w31.w, x1.w);
    a0 = a0 + ((float)s4.x * dab) * (float)(int)d0;
    a1 = a1 + ((float)s4.y * dab) * (float)(int)d1;
    a2 = a2 + ((float)s4.z * dab) * (float)(int)d2;
    a3 = a3 + ((float)s4.w * dab) * (float)(int)d3;
  }
  a0 = wave_tree_f(a0); a1 = wave_tree_f(a1); a2 = wave_tree_f(a2); a3 = wave_tree_f(a3);
  if (l == 0u) *(G f32x4 *)(o + r0) = (f32x4){a0, a1, a2, a3};
  if (!moe_arrive(cnt + s * nblk + j, 2u)) return;
  if (tid() < 32u) {
    const u32 i = 32u * j + tid();
    const float v = moe_swiglu_v(o[i], o[eff + i]);
    o[i] = v;
    quant_wave(v, j, mq + (unsigned long)s * qstr, nblk);
  }
}

KERNEL ie_gexp_dnl(const G u32 *qw, const G u16 *qs, const G u8 *xq, G float *y, u32 rows, u32 nb, const G u32 *route,
                   u32 qwn, u32 qsn, u32 astr, G float *out, const G float *res, u32 K, G u32 *cnt) {
  const u32 s = tokid(), e = route[s];
  gexp_half_rows(wgid(), IE_KIND_Q8T, qw + (unsigned long)e * qwn, qs + (unsigned long)e * qsn,
                 xq + (unsigned long)s * astr, y + (unsigned long)s * rows, rows, nb);
  if (!moe_arrive(cnt + wgid(), K)) return;
  if (tid() < 16u) {
    const u32 j = 16u * wgid() + tid();
    const G float *wt = (const G float *)(route + K);
    float acc = 0.0f;
    for (u32 k = 0; k < K; k++) acc = __builtin_fmaf(wt[k], y[(unsigned long)k * rows + j], acc);
    out[j] = res ? res[j] + acc : acc;
  }
}

/* decode-expert: bitwise-exact 4-row/wave temporal down GEMV (ie_gexp_dnl_r4t) */
KERNEL ie_gexp_dnl_r4t(const G u32 *qw, const G u16 *qs, const G u8 *xq, G float *y, u32 rows, u32 nb, const G u32 *route,
                       u32 qwn, u32 qsn, u32 astr, G float *out, const G float *res, u32 K, G u32 *cnt) {
#pragma clang fp contract(off)
  const u32 s = tokid(), e = route[s], g = wgid(), wv = tid() >> 5, l = lane();
  const u32 b = l & 15u, hl = l >> 4;
  const u32 r0 = (g * 8u + wv) * 4u + hl;
  const G u32 *w = qw + (unsigned long)e * qwn;
  const G f16 *q = (const G f16 *)(qs + (unsigned long)e * qsn);
  const G u8 *x = xq + (unsigned long)s * astr;
  G float *yo = y + (unsigned long)s * rows;
  float v0 = 0.0f, v1 = 0.0f;
  if (b < nb) {
    const G u32 *aw = (const G u32 *)x;
    const float dab = ((const G float *)(x + 32u * nb))[b];
    const u32x4 a0 = *(const G u32x4 *)(aw + b * 8u);
    const u32x4 a1 = *(const G u32x4 *)(aw + b * 8u + 4u);
    const u32 av[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
    const u32 bi0 = ie_q8t_blk(r0, b, nb);
    const u32 bi1 = bi0 + 2u;
    const u32x4 w00 = *(const G u32x4 *)(w + bi0 * 8u), w01 = *(const G u32x4 *)(w + bi0 * 8u + 4u);
    const u32x4 w10 = *(const G u32x4 *)(w + bi1 * 8u), w11 = *(const G u32x4 *)(w + bi1 * 8u + 4u);
    const float sc0 = (float)q[bi0] * dab, sc1 = (float)q[bi1] * dab;
    const Mem am = {av};
    const u32 wq0[8] = {w00.x, w00.y, w00.z, w00.w, w01.x, w01.y, w01.z, w01.w};
    const u32 wq1[8] = {w10.x, w10.y, w10.z, w10.w, w11.x, w11.y, w11.z, w11.w};
    const Mem qm0 = {wq0}, qm1 = {wq1};
    v0 = sc0 * (float)(int)ie_q8q8_block(qm0, 0u, am, 0u);
    v1 = sc1 * (float)(int)ie_q8q8_block(qm1, 0u, am, 0u);
  }
  v0 = half_tree_f(v0);
  v1 = half_tree_f(v1);
  if (b == 0u) {
    yo[r0] = v0;
    yo[r0 + 2u] = v1;
  }
  if (!moe_arrive(cnt + g, K)) return;
  if (tid() < 32u) {
    const u32 j = 32u * g + tid();
    const G float *wt = (const G float *)(route + K);
    float acc = 0.0f;
    for (u32 k = 0; k < K; k++) acc = __builtin_fmaf(wt[k], y[(unsigned long)k * rows + j], acc);
    out[j] = res ? res[j] + acc : acc;
  }
}

/* wc-2: 4-row/wave temporal down GEMV (ie_gexp_dnl_r4t mapping). Each lane
 * owns an adjacent row pair: lanes 0-15 rows 4t and 4t + 1, lanes 16-31 rows
 * 4t + 2 and 4t + 3, so a lane reads one 64 B contiguous weight region (one
 * base pointer, offset loads), the two f16 scales in one 32-bit load and the
 * pair in one 64-bit store. A lane's rows are stored to y bitwise as before;
 * the block terms are the same 16 v_dot4 and the same half-tree. Arrival:
 * one barrier (waves 1-7 leave); wave 0's lane 0 counts and the flag comes
 * back by v_readlane, so no second barrier and no LDS flag. */
static inline int wc2_arrive(G u32 *count, u32 n) {
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
  barrier();
  if (tid() >= 32u) return 0;
  u32 last = 0u;
  if (lane() == 0u) last = __scoped_atomic_fetch_add(count, 1u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE) == n - 1u;
  last = (u32)__builtin_amdgcn_readlane((int)last, 0);
  if (!last) return 0;
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
  if (lane() == 0u) *count = 0u;
  return 1;
}
KERNEL ie_gexp_dnl_w2(const G u32 *qw, const G u16 *qs, const G u8 *xq, G float *y, u32 rows, u32 nb, const G u32 *route,
                      u32 qwn, u32 qsn, u32 astr, G float *out, const G float *res, u32 K, G u32 *cnt) {
#pragma clang fp contract(off)
  typedef float f32x2 __attribute__((ext_vector_type(2)));
  typedef _Float16 f16x2 __attribute__((ext_vector_type(2)));
  const u32 s = tokid(), e = route[s], g = wgid(), l = lane();
  const u32 b = l & 15u, hl = l >> 4, t = g * 8u + (tid() >> 5);
  const u32 r0 = t * 4u + hl * 2u;
  const u32 bi0 = ie_q8t_blk(r0, b, nb);
  const G u32 *wp = qw + (unsigned long)e * qwn + (unsigned long)bi0 * 8u;
  const G f16 *qp = (const G f16 *)(qs + (unsigned long)e * qsn) + bi0;
  const G u8 *x = xq + (unsigned long)s * astr;
  G float *yo = y + (unsigned long)s * rows;
  float v0 = 0.0f, v1 = 0.0f;
  if (b < nb) {
    const G u32 *aw = (const G u32 *)x;
    const f16x2 s01 = *(const G f16x2 *)qp;
    const float dab = ((const G float *)(x + 32u * nb))[b];
    const u32x4 a0 = *(const G u32x4 *)(aw + b * 8u);
    const u32x4 w00 = *(const G u32x4 *)(wp), w01 = *(const G u32x4 *)(wp + 4u);
    const u32x4 a1 = *(const G u32x4 *)(aw + b * 8u + 4u);
    const u32x4 w10 = *(const G u32x4 *)(wp + 8u), w11 = *(const G u32x4 *)(wp + 12u);
    u32 d0 = ie_dot4_ss(0u, w00.x, a0.x);
    u32 d1 = ie_dot4_ss(0u, w10.x, a0.x);
    d0 = ie_dot4_ss(d0, w00.y, a0.y);
    d1 = ie_dot4_ss(d1, w10.y, a0.y);
    d0 = ie_dot4_ss(d0, w00.z, a0.z);
    d1 = ie_dot4_ss(d1, w10.z, a0.z);
    d0 = ie_dot4_ss(d0, w00.w, a0.w);
    d1 = ie_dot4_ss(d1, w10.w, a0.w);
    d0 = ie_dot4_ss(d0, w01.x, a1.x);
    d1 = ie_dot4_ss(d1, w11.x, a1.x);
    d0 = ie_dot4_ss(d0, w01.y, a1.y);
    d1 = ie_dot4_ss(d1, w11.y, a1.y);
    d0 = ie_dot4_ss(d0, w01.z, a1.z);
    d1 = ie_dot4_ss(d1, w11.z, a1.z);
    d0 = ie_dot4_ss(d0, w01.w, a1.w);
    d1 = ie_dot4_ss(d1, w11.w, a1.w);
    const float sc0 = (float)s01.x * dab, sc1 = (float)s01.y * dab;
    v0 = sc0 * (float)(int)d0;
    v1 = sc1 * (float)(int)d1;
  }
  v0 = half_tree_f(v0);
  v1 = half_tree_f(v1);
  if (b == 0u) *(G f32x2 *)(yo + r0) = (f32x2){v0, v1};
  if (!wc2_arrive(cnt + g, K)) return;
  const u32 j = 32u * g + l;
  const G float *wt = (const G float *)(route + K);
  float acc = 0.0f;
  const G float *yp = y + j;
  for (u32 k = 0; k < K; k++) {
    acc = __builtin_fmaf(wt[k], *yp, acc);
    yp += rows;
  }
  out[j] = res ? res[j] + acc : acc;
}

/* wc-2: the ie_gexp_dnl_w2 body with per-wave arrival: every wave of the
 * workgroup releases its own 4 rows (the fence's store wait is wave-wide)
 * and counts itself, n = 8 K, so the last wave to arrive sums its group's
 * 32 rows. No barrier at all; the counter reset is the arriving wave's. */
static inline int wc4_arrive(G u32 *count, u32 n) {
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
  u32 old = 0u;
  if (lane() == 0u) old = __scoped_atomic_fetch_add(count, 1u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
  if ((u32)__builtin_amdgcn_readlane((int)old, 0) != n - 1u) return 0;
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
  if (lane() == 0u) *count = 0u;
  return 1;
}
/* wc5/wc6 arrival: the counter's old value comes back with one
 * v_readfirstlane (no mbcnt add), and the reset is the whole wave storing 0
 * to the one counter (a coalesced benign same-value store), so neither the
 * compare nor the reset needs a lane mask. */
static inline int wc5_arrive(G u32 *count, u32 n) {
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
  u32 old = 0u;
  if (lane() == 0u) old = __scoped_atomic_fetch_add(count, 1u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
  if ((u32)__builtin_amdgcn_readfirstlane((int)old) != n - 1u) return 0;
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
  *count = 0u;
  return 1;
}
KERNEL ie_gexp_dnl_w4(const G u32 *qw, const G u16 *qs, const G u8 *xq, G float *y, u32 rows, u32 nb, const G u32 *route,
                      u32 qwn, u32 qsn, u32 astr, G float *out, const G float *res, u32 K, G u32 *cnt) {
#pragma clang fp contract(off)
  typedef float f32x2 __attribute__((ext_vector_type(2)));
  typedef _Float16 f16x2 __attribute__((ext_vector_type(2)));
  const u32 s = tokid(), e = route[s], g = wgid(), l = lane();
  const u32 b = l & 15u, hl = l >> 4, t = g * 8u + (tid() >> 5);
  const u32 r0 = t * 4u + hl * 2u;
  const u32 bi0 = ie_q8t_blk(r0, b, nb);
  const G u32 *wp = qw + (unsigned long)e * qwn + (unsigned long)bi0 * 8u;
  const G f16 *qp = (const G f16 *)(qs + (unsigned long)e * qsn) + bi0;
  const G u8 *x = xq + (unsigned long)s * astr;
  G float *yo = y + (unsigned long)s * rows;
  float v0 = 0.0f, v1 = 0.0f;
  if (b < nb) {
    const G u32 *aw = (const G u32 *)x;
    const f16x2 s01 = *(const G f16x2 *)qp;
    const float dab = ((const G float *)(x + 32u * nb))[b];
    const u32x4 a0 = *(const G u32x4 *)(aw + b * 8u);
    const u32x4 w00 = *(const G u32x4 *)(wp), w01 = *(const G u32x4 *)(wp + 4u);
    const u32x4 a1 = *(const G u32x4 *)(aw + b * 8u + 4u);
    const u32x4 w10 = *(const G u32x4 *)(wp + 8u), w11 = *(const G u32x4 *)(wp + 12u);
    u32 d0 = ie_dot4_ss(0u, w00.x, a0.x);
    u32 d1 = ie_dot4_ss(0u, w10.x, a0.x);
    d0 = ie_dot4_ss(d0, w00.y, a0.y);
    d1 = ie_dot4_ss(d1, w10.y, a0.y);
    d0 = ie_dot4_ss(d0, w00.z, a0.z);
    d1 = ie_dot4_ss(d1, w10.z, a0.z);
    d0 = ie_dot4_ss(d0, w00.w, a0.w);
    d1 = ie_dot4_ss(d1, w10.w, a0.w);
    d0 = ie_dot4_ss(d0, w01.x, a1.x);
    d1 = ie_dot4_ss(d1, w11.x, a1.x);
    d0 = ie_dot4_ss(d0, w01.y, a1.y);
    d1 = ie_dot4_ss(d1, w11.y, a1.y);
    d0 = ie_dot4_ss(d0, w01.z, a1.z);
    d1 = ie_dot4_ss(d1, w11.z, a1.z);
    d0 = ie_dot4_ss(d0, w01.w, a1.w);
    d1 = ie_dot4_ss(d1, w11.w, a1.w);
    const float sc0 = (float)s01.x * dab, sc1 = (float)s01.y * dab;
    v0 = sc0 * (float)(int)d0;
    v1 = sc1 * (float)(int)d1;
  }
  v0 = half_tree_f(v0);
  v1 = half_tree_f(v1);
  if (b == 0u) *(G f32x2 *)(yo + r0) = (f32x2){v0, v1};
  if (!wc4_arrive(cnt + g, 8u * K)) return;
  const u32 j = 32u * g + l;
  const G float *wt = (const G float *)(route + K);
  float acc = 0.0f;
  const G float *yp = y + j;
  for (u32 k = 0; k < K; k++) {
    acc = __builtin_fmaf(wt[k], *yp, acc);
    yp += rows;
  }
  out[j] = res ? res[j] + acc : acc;
}
KERNEL ie_gexp_dnl_w5(const G u32 *qw, const G u16 *qs, const G u8 *xq, G float *y, u32 rows, u32 nb, const G u32 *route,
                      u32 qwn, u32 qsn, u32 astr, G float *out, const G float *res, u32 K, G u32 *cnt) {
#pragma clang fp contract(off)
  typedef float f32x2 __attribute__((ext_vector_type(2)));
  typedef _Float16 f16x2 __attribute__((ext_vector_type(2)));
  const u32 s = tokid(), e = route[s], g = wgid(), l = lane();
  const u32 b = l & 15u, hl = l >> 4, t = g * 8u + (tid() >> 5);
  const u32 r0 = t * 4u + hl * 2u;
  const u32 bi0 = ie_q8t_blk(r0, b, nb);
  const G u32 *wp = qw + (unsigned long)e * qwn + (unsigned long)bi0 * 8u;
  const G f16 *qp = (const G f16 *)(qs + (unsigned long)e * qsn) + bi0;
  const G u8 *x = xq + (unsigned long)s * astr;
  G float *yo = y + (unsigned long)s * rows;
  float v0 = 0.0f, v1 = 0.0f;
  if (b < nb) {
    const G u32 *aw = (const G u32 *)x;
    const f16x2 s01 = *(const G f16x2 *)qp;
    const float dab = ((const G float *)(x + 32u * nb))[b];
    const u32x4 a0 = *(const G u32x4 *)(aw + b * 8u);
    const u32x4 w00 = *(const G u32x4 *)(wp), w01 = *(const G u32x4 *)(wp + 4u);
    const u32x4 a1 = *(const G u32x4 *)(aw + b * 8u + 4u);
    const u32x4 w10 = *(const G u32x4 *)(wp + 8u), w11 = *(const G u32x4 *)(wp + 12u);
    u32 d0 = ie_dot4_ss(0u, w00.x, a0.x);
    u32 d1 = ie_dot4_ss(0u, w10.x, a0.x);
    d0 = ie_dot4_ss(d0, w00.y, a0.y);
    d1 = ie_dot4_ss(d1, w10.y, a0.y);
    d0 = ie_dot4_ss(d0, w00.z, a0.z);
    d1 = ie_dot4_ss(d1, w10.z, a0.z);
    d0 = ie_dot4_ss(d0, w00.w, a0.w);
    d1 = ie_dot4_ss(d1, w10.w, a0.w);
    d0 = ie_dot4_ss(d0, w01.x, a1.x);
    d1 = ie_dot4_ss(d1, w11.x, a1.x);
    d0 = ie_dot4_ss(d0, w01.y, a1.y);
    d1 = ie_dot4_ss(d1, w11.y, a1.y);
    d0 = ie_dot4_ss(d0, w01.z, a1.z);
    d1 = ie_dot4_ss(d1, w11.z, a1.z);
    d0 = ie_dot4_ss(d0, w01.w, a1.w);
    d1 = ie_dot4_ss(d1, w11.w, a1.w);
    const float sc0 = (float)s01.x * dab, sc1 = (float)s01.y * dab;
    v0 = sc0 * (float)(int)d0;
    v1 = sc1 * (float)(int)d1;
  }
  v0 = half_tree_f(v0);
  v1 = half_tree_f(v1);
  if (b == 0u) *(G f32x2 *)(yo + r0) = (f32x2){v0, v1};
  if (!wc5_arrive(cnt + g, 8u * K)) return;
  const u32 j = 32u * g + l;
  const G float *wt = (const G float *)(route + K);
  float acc = 0.0f;
  const G float *yp = y + j;
  for (u32 k = 0; k < K; k++) {
    acc = __builtin_fmaf(wt[k], *yp, acc);
    yp += rows;
  }
  out[j] = res ? res[j] + acc : acc;
}
/* wc7: wc4's arrival with the reset done by the whole arriving wave (one
 * coalesced store of the same 0; no lane mask for it). */
static inline int wc7_arrive(G u32 *count, u32 n) {
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
  u32 old = 0u;
  if (lane() == 0u) old = __scoped_atomic_fetch_add(count, 1u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
  if ((u32)__builtin_amdgcn_readlane((int)old, 0) != n - 1u) return 0;
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
  *count = 0u;
  return 1;
}
/* wc-2: the w4 body, addresses as a uniform base + a 32-bit vector byte
 * offset (the voffset global-load form), so the tiled weight block, the two
 * scales, the row-pair store and the sum's slots need no 64-bit vector
 * address arithmetic. */
KERNEL ie_gexp_dnl_w6(const G u32 *qw, const G u16 *qs, const G u8 *xq, G float *y, u32 rows, u32 nb, const G u32 *route,
                      u32 qwn, u32 qsn, u32 astr, G float *out, const G float *res, u32 K, G u32 *cnt) {
#pragma clang fp contract(off)
  typedef float f32x2 __attribute__((ext_vector_type(2)));
  typedef _Float16 f16x2 __attribute__((ext_vector_type(2)));
  const u32 s = tokid(), e = route[s], g = wgid(), l = lane();
  const u32 b = l & 15u, hl = l >> 4, t = g * 8u + (tid() >> 5);
  const u32 r0 = t * 4u + hl * 2u;
  const u32 bi0 = ie_q8t_blk(r0, b, nb);
  const G u8 *wb = (const G u8 *)qw + (unsigned long)e * (unsigned long)qwn * 4u;
  const G u8 *qb = (const G u8 *)(qs + (unsigned long)e * qsn);
  const G u8 *x = xq + (unsigned long)s * astr;
  const G u8 *yo = (const G u8 *)y + (unsigned long)s * rows * 4u;
  const u32 woff = bi0 * 32u, qoff = bi0 * 2u, roff = r0 * 4u;
  float v0 = 0.0f, v1 = 0.0f;
  if (b < nb) {
    const G u32 *aw = (const G u32 *)x;
    const f16x2 s01 = *(const G f16x2 *)(qb + qoff);
    const float dab = ((const G float *)(x + 32u * nb))[b];
    const u32x4 a0 = *(const G u32x4 *)(aw + b * 8u);
    const u32x4 w00 = *(const G u32x4 *)(wb + woff), w01 = *(const G u32x4 *)(wb + woff + 16u);
    const u32x4 a1 = *(const G u32x4 *)(aw + b * 8u + 4u);
    const u32x4 w10 = *(const G u32x4 *)(wb + woff + 32u), w11 = *(const G u32x4 *)(wb + woff + 48u);
    u32 d0 = ie_dot4_ss(0u, w00.x, a0.x);
    u32 d1 = ie_dot4_ss(0u, w10.x, a0.x);
    d0 = ie_dot4_ss(d0, w00.y, a0.y);
    d1 = ie_dot4_ss(d1, w10.y, a0.y);
    d0 = ie_dot4_ss(d0, w00.z, a0.z);
    d1 = ie_dot4_ss(d1, w10.z, a0.z);
    d0 = ie_dot4_ss(d0, w00.w, a0.w);
    d1 = ie_dot4_ss(d1, w10.w, a0.w);
    d0 = ie_dot4_ss(d0, w01.x, a1.x);
    d1 = ie_dot4_ss(d1, w11.x, a1.x);
    d0 = ie_dot4_ss(d0, w01.y, a1.y);
    d1 = ie_dot4_ss(d1, w11.y, a1.y);
    d0 = ie_dot4_ss(d0, w01.z, a1.z);
    d1 = ie_dot4_ss(d1, w11.z, a1.z);
    d0 = ie_dot4_ss(d0, w01.w, a1.w);
    d1 = ie_dot4_ss(d1, w11.w, a1.w);
    const float sc0 = (float)s01.x * dab, sc1 = (float)s01.y * dab;
    v0 = sc0 * (float)(int)d0;
    v1 = sc1 * (float)(int)d1;
  }
  v0 = half_tree_f(v0);
  v1 = half_tree_f(v1);
  if (b == 0u) *(G f32x2 *)(yo + roff) = (f32x2){v0, v1};
  if (!wc4_arrive(cnt + g, 8u * K)) return;
  const u32 j = 32u * g + l;
  const G float *wt = (const G float *)(route + K);
  const G u8 *yb = (const G u8 *)y;
  const G u8 *ob = (const G u8 *)out;
  u32 yo4 = j * 4u;
  float acc = 0.0f;
  for (u32 k = 0; k < K; k++) {
    acc = __builtin_fmaf(wt[k], *(const G float *)(yb + yo4), acc);
    yo4 += rows * 4u;
  }
  *(G float *)(ob + j * 4u) = res ? res[j] + acc : acc;
}
/* wc-2: w6 + wc7's wave reset + the sum's K use (wt) hoisted before the
 * arrival, so the kernel does not re-load K after the counter (the sum reads
 * y with the ordinary temporal load: the rows were just written by peer
 * workgroups and must be read through L2). */
KERNEL ie_gexp_dnl_w8(const G u32 *qw, const G u16 *qs, const G u8 *xq, G float *y, u32 rows, u32 nb, const G u32 *route,
                      u32 qwn, u32 qsn, u32 astr, G float *out, const G float *res, u32 K, G u32 *cnt) {
#pragma clang fp contract(off)
  typedef float f32x2 __attribute__((ext_vector_type(2)));
  typedef _Float16 f16x2 __attribute__((ext_vector_type(2)));
  const u32 s = tokid(), e = route[s], g = wgid(), l = lane();
  const u32 b = l & 15u, hl = l >> 4, t = g * 8u + (tid() >> 5);
  const u32 r0 = t * 4u + hl * 2u;
  const u32 bi0 = ie_q8t_blk(r0, b, nb);
  const G u8 *wb = (const G u8 *)qw + (unsigned long)e * (unsigned long)qwn * 4u;
  const G u8 *qb = (const G u8 *)(qs + (unsigned long)e * qsn);
  const G u8 *x = xq + (unsigned long)s * astr;
  const G u8 *yo = (const G u8 *)y + (unsigned long)s * rows * 4u;
  const G float *wt = (const G float *)(route + K);
  const G u8 *ob = (const G u8 *)out;
  const u32 woff = bi0 * 32u, qoff = bi0 * 2u, roff = r0 * 4u;
  float v0 = 0.0f, v1 = 0.0f;
  if (b < nb) {
    const G u32 *aw = (const G u32 *)x;
    const f16x2 s01 = *(const G f16x2 *)(qb + qoff);
    const float dab = ((const G float *)(x + 32u * nb))[b];
    const u32x4 a0 = *(const G u32x4 *)(aw + b * 8u);
    const u32x4 w00 = *(const G u32x4 *)(wb + woff), w01 = *(const G u32x4 *)(wb + woff + 16u);
    const u32x4 a1 = *(const G u32x4 *)(aw + b * 8u + 4u);
    const u32x4 w10 = *(const G u32x4 *)(wb + woff + 32u), w11 = *(const G u32x4 *)(wb + woff + 48u);
    u32 d0 = ie_dot4_ss(0u, w00.x, a0.x);
    u32 d1 = ie_dot4_ss(0u, w10.x, a0.x);
    d0 = ie_dot4_ss(d0, w00.y, a0.y);
    d1 = ie_dot4_ss(d1, w10.y, a0.y);
    d0 = ie_dot4_ss(d0, w00.z, a0.z);
    d1 = ie_dot4_ss(d1, w10.z, a0.z);
    d0 = ie_dot4_ss(d0, w00.w, a0.w);
    d1 = ie_dot4_ss(d1, w10.w, a0.w);
    d0 = ie_dot4_ss(d0, w01.x, a1.x);
    d1 = ie_dot4_ss(d1, w11.x, a1.x);
    d0 = ie_dot4_ss(d0, w01.y, a1.y);
    d1 = ie_dot4_ss(d1, w11.y, a1.y);
    d0 = ie_dot4_ss(d0, w01.z, a1.z);
    d1 = ie_dot4_ss(d1, w11.z, a1.z);
    d0 = ie_dot4_ss(d0, w01.w, a1.w);
    d1 = ie_dot4_ss(d1, w11.w, a1.w);
    const float sc0 = (float)s01.x * dab, sc1 = (float)s01.y * dab;
    v0 = sc0 * (float)(int)d0;
    v1 = sc1 * (float)(int)d1;
  }
  v0 = half_tree_f(v0);
  v1 = half_tree_f(v1);
  if (b == 0u) *(G f32x2 *)(yo + roff) = (f32x2){v0, v1};
  if (!wc7_arrive(cnt + g, 8u * K)) return;
  const u32 j = 32u * g + l;
  const G u8 *yb = (const G u8 *)y;
  u32 yo4 = j * 4u;
  float acc = 0.0f;
  for (u32 k = 0; k < K; k++) {
    acc = __builtin_fmaf(wt[k], *(const G float *)(yb + yo4), acc);
    yo4 += rows * 4u;
  }
  *(G float *)(ob + j * 4u) = res ? res[j] + acc : acc;
}
/* wc-2: w8 + the residual read issued before the slot loop (its latency
 * overlaps the loop) and the zeroed lanes chosen by a select instead of an
 * exec-masked load block. */
KERNEL ie_gexp_dnl_w9(const G u32 *qw, const G u16 *qs, const G u8 *xq, G float *y, u32 rows, u32 nb, const G u32 *route,
                      u32 qwn, u32 qsn, u32 astr, G float *out, const G float *res, u32 K, G u32 *cnt) {
#pragma clang fp contract(off)
  typedef float f32x2 __attribute__((ext_vector_type(2)));
  typedef _Float16 f16x2 __attribute__((ext_vector_type(2)));
  const u32 s = tokid(), e = route[s], g = wgid(), l = lane();
  const u32 b = l & 15u, hl = l >> 4, t = g * 8u + (tid() >> 5);
  const u32 r0 = t * 4u + hl * 2u;
  const u32 bi0 = ie_q8t_blk(r0, b, nb);
  const G u8 *wb = (const G u8 *)qw + (unsigned long)e * (unsigned long)qwn * 4u;
  const G u8 *qb = (const G u8 *)(qs + (unsigned long)e * qsn);
  const G u8 *x = xq + (unsigned long)s * astr;
  const G u8 *yo = (const G u8 *)y + (unsigned long)s * rows * 4u;
  const G float *wt = (const G float *)(route + K);
  const G u8 *ob = (const G u8 *)out;
  const u32 woff = bi0 * 32u, qoff = bi0 * 2u, roff = r0 * 4u;
  float v0 = 0.0f, v1 = 0.0f;
  if (b < nb) {
    const G u32 *aw = (const G u32 *)x;
    const f16x2 s01 = *(const G f16x2 *)(qb + qoff);
    const float dab = ((const G float *)(x + 32u * nb))[b];
    const u32x4 a0 = *(const G u32x4 *)(aw + b * 8u);
    const u32x4 w00 = *(const G u32x4 *)(wb + woff), w01 = *(const G u32x4 *)(wb + woff + 16u);
    const u32x4 a1 = *(const G u32x4 *)(aw + b * 8u + 4u);
    const u32x4 w10 = *(const G u32x4 *)(wb + woff + 32u), w11 = *(const G u32x4 *)(wb + woff + 48u);
    u32 d0 = ie_dot4_ss(0u, w00.x, a0.x);
    u32 d1 = ie_dot4_ss(0u, w10.x, a0.x);
    d0 = ie_dot4_ss(d0, w00.y, a0.y);
    d1 = ie_dot4_ss(d1, w10.y, a0.y);
    d0 = ie_dot4_ss(d0, w00.z, a0.z);
    d1 = ie_dot4_ss(d1, w10.z, a0.z);
    d0 = ie_dot4_ss(d0, w00.w, a0.w);
    d1 = ie_dot4_ss(d1, w10.w, a0.w);
    d0 = ie_dot4_ss(d0, w01.x, a1.x);
    d1 = ie_dot4_ss(d1, w11.x, a1.x);
    d0 = ie_dot4_ss(d0, w01.y, a1.y);
    d1 = ie_dot4_ss(d1, w11.y, a1.y);
    d0 = ie_dot4_ss(d0, w01.z, a1.z);
    d1 = ie_dot4_ss(d1, w11.z, a1.z);
    d0 = ie_dot4_ss(d0, w01.w, a1.w);
    d1 = ie_dot4_ss(d1, w11.w, a1.w);
    const float sc0 = (float)s01.x * dab, sc1 = (float)s01.y * dab;
    v0 = sc0 * (float)(int)d0;
    v1 = sc1 * (float)(int)d1;
  }
  v0 = half_tree_f(v0);
  v1 = half_tree_f(v1);
  if (b == 0u) *(G f32x2 *)(yo + roff) = (f32x2){v0, v1};
  if (!wc7_arrive(cnt + g, 8u * K)) return;
  const u32 j = 32u * g + l;
  const G u8 *yb = (const G u8 *)y;
  float rv = 0.0f;
  if (res) rv = res[j];
  u32 yo4 = j * 4u;
  float acc = 0.0f;
  for (u32 k = 0; k < K; k++) {
    acc = __builtin_fmaf(wt[k], *(const G float *)(yb + yo4), acc);
    yo4 += rows * 4u;
  }
  *(G float *)(ob + j * 4u) = res ? rv + acc : acc;
}
/* wc-2: w9 with the two expert bases from one product: for the tiled Q8
 * matrix qwn = 8 qsn (the host computes both from the same rows x nb
 * blocks), so the weight base is qw + 32 e qsn bytes and the scale base is
 * qs + 2 e qsn bytes. */
KERNEL ie_gexp_dnl_w10(const G u32 *qw, const G u16 *qs, const G u8 *xq, G float *y, u32 rows, u32 nb, const G u32 *route,
                       u32 qwn, u32 qsn, u32 astr, G float *out, const G float *res, u32 K, G u32 *cnt) {
#pragma clang fp contract(off)
  typedef float f32x2 __attribute__((ext_vector_type(2)));
  typedef _Float16 f16x2 __attribute__((ext_vector_type(2)));
  const u32 s = tokid(), e = route[s], g = wgid(), l = lane();
  const u32 b = l & 15u, hl = l >> 4, t = g * 8u + (tid() >> 5);
  const u32 r0 = t * 4u + hl * 2u;
  const u32 bi0 = ie_q8t_blk(r0, b, nb);
  const unsigned long eq = (unsigned long)e * qsn;
  const G u8 *wb = (const G u8 *)qw + eq * 32u;
  const G u8 *qb = (const G u8 *)qs + eq * 2u;
  const G u8 *x = xq + (unsigned long)s * astr;
  const G u8 *yo = (const G u8 *)y + (unsigned long)s * rows * 4u;
  const G float *wt = (const G float *)(route + K);
  const G u8 *ob = (const G u8 *)out;
  const u32 woff = bi0 * 32u, qoff = bi0 * 2u, roff = r0 * 4u;
  (void)qwn;
  float v0 = 0.0f, v1 = 0.0f;
  if (b < nb) {
    const G u32 *aw = (const G u32 *)x;
    const f16x2 s01 = *(const G f16x2 *)(qb + qoff);
    const float dab = ((const G float *)(x + 32u * nb))[b];
    const u32x4 a0 = *(const G u32x4 *)(aw + b * 8u);
    const u32x4 w00 = *(const G u32x4 *)(wb + woff), w01 = *(const G u32x4 *)(wb + woff + 16u);
    const u32x4 a1 = *(const G u32x4 *)(aw + b * 8u + 4u);
    const u32x4 w10 = *(const G u32x4 *)(wb + woff + 32u), w11 = *(const G u32x4 *)(wb + woff + 48u);
    u32 d0 = ie_dot4_ss(0u, w00.x, a0.x);
    u32 d1 = ie_dot4_ss(0u, w10.x, a0.x);
    d0 = ie_dot4_ss(d0, w00.y, a0.y);
    d1 = ie_dot4_ss(d1, w10.y, a0.y);
    d0 = ie_dot4_ss(d0, w00.z, a0.z);
    d1 = ie_dot4_ss(d1, w10.z, a0.z);
    d0 = ie_dot4_ss(d0, w00.w, a0.w);
    d1 = ie_dot4_ss(d1, w10.w, a0.w);
    d0 = ie_dot4_ss(d0, w01.x, a1.x);
    d1 = ie_dot4_ss(d1, w11.x, a1.x);
    d0 = ie_dot4_ss(d0, w01.y, a1.y);
    d1 = ie_dot4_ss(d1, w11.y, a1.y);
    d0 = ie_dot4_ss(d0, w01.z, a1.z);
    d1 = ie_dot4_ss(d1, w11.z, a1.z);
    d0 = ie_dot4_ss(d0, w01.w, a1.w);
    d1 = ie_dot4_ss(d1, w11.w, a1.w);
    const float sc0 = (float)s01.x * dab, sc1 = (float)s01.y * dab;
    v0 = sc0 * (float)(int)d0;
    v1 = sc1 * (float)(int)d1;
  }
  v0 = half_tree_f(v0);
  v1 = half_tree_f(v1);
  if (b == 0u) *(G f32x2 *)(yo + roff) = (f32x2){v0, v1};
  if (!wc7_arrive(cnt + g, 8u * K)) return;
  const u32 j = 32u * g + l;
  const G u8 *yb = (const G u8 *)y;
  float rv = 0.0f;
  if (res) rv = res[j];
  u32 yo4 = j * 4u;
  float acc = 0.0f;
  for (u32 k = 0; k < K; k++) {
    acc = __builtin_fmaf(wt[k], *(const G float *)(yb + yo4), acc);
    yo4 += rows * 4u;
  }
  *(G float *)(ob + j * 4u) = res ? rv + acc : acc;
}
/* wc-2: w9 with the residual read issued before the arrival, so its latency
 * hides under the counter's round trip instead of following the slot loop. */
KERNEL ie_gexp_dnl_w11(const G u32 *qw, const G u16 *qs, const G u8 *xq, G float *y, u32 rows, u32 nb, const G u32 *route,
                       u32 qwn, u32 qsn, u32 astr, G float *out, const G float *res, u32 K, G u32 *cnt) {
#pragma clang fp contract(off)
  typedef float f32x2 __attribute__((ext_vector_type(2)));
  typedef _Float16 f16x2 __attribute__((ext_vector_type(2)));
  const u32 s = tokid(), e = route[s], g = wgid(), l = lane();
  const u32 b = l & 15u, hl = l >> 4, t = g * 8u + (tid() >> 5);
  const u32 r0 = t * 4u + hl * 2u;
  const u32 j = 32u * g + l;
  const u32 bi0 = ie_q8t_blk(r0, b, nb);
  const G u8 *wb = (const G u8 *)qw + (unsigned long)e * (unsigned long)qwn * 4u;
  const G u8 *qb = (const G u8 *)(qs + (unsigned long)e * qsn);
  const G u8 *x = xq + (unsigned long)s * astr;
  const G u8 *yo = (const G u8 *)y + (unsigned long)s * rows * 4u;
  const G float *wt = (const G float *)(route + K);
  const G u8 *ob = (const G u8 *)out;
  const u32 woff = bi0 * 32u, qoff = bi0 * 2u, roff = r0 * 4u;
  float rv = 0.0f;
  if (res) rv = res[j];
  float v0 = 0.0f, v1 = 0.0f;
  if (b < nb) {
    const G u32 *aw = (const G u32 *)x;
    const f16x2 s01 = *(const G f16x2 *)(qb + qoff);
    const float dab = ((const G float *)(x + 32u * nb))[b];
    const u32x4 a0 = *(const G u32x4 *)(aw + b * 8u);
    const u32x4 w00 = *(const G u32x4 *)(wb + woff), w01 = *(const G u32x4 *)(wb + woff + 16u);
    const u32x4 a1 = *(const G u32x4 *)(aw + b * 8u + 4u);
    const u32x4 w10 = *(const G u32x4 *)(wb + woff + 32u), w11 = *(const G u32x4 *)(wb + woff + 48u);
    u32 d0 = ie_dot4_ss(0u, w00.x, a0.x);
    u32 d1 = ie_dot4_ss(0u, w10.x, a0.x);
    d0 = ie_dot4_ss(d0, w00.y, a0.y);
    d1 = ie_dot4_ss(d1, w10.y, a0.y);
    d0 = ie_dot4_ss(d0, w00.z, a0.z);
    d1 = ie_dot4_ss(d1, w10.z, a0.z);
    d0 = ie_dot4_ss(d0, w00.w, a0.w);
    d1 = ie_dot4_ss(d1, w10.w, a0.w);
    d0 = ie_dot4_ss(d0, w01.x, a1.x);
    d1 = ie_dot4_ss(d1, w11.x, a1.x);
    d0 = ie_dot4_ss(d0, w01.y, a1.y);
    d1 = ie_dot4_ss(d1, w11.y, a1.y);
    d0 = ie_dot4_ss(d0, w01.z, a1.z);
    d1 = ie_dot4_ss(d1, w11.z, a1.z);
    d0 = ie_dot4_ss(d0, w01.w, a1.w);
    d1 = ie_dot4_ss(d1, w11.w, a1.w);
    const float sc0 = (float)s01.x * dab, sc1 = (float)s01.y * dab;
    v0 = sc0 * (float)(int)d0;
    v1 = sc1 * (float)(int)d1;
  }
  v0 = half_tree_f(v0);
  v1 = half_tree_f(v1);
  if (b == 0u) *(G f32x2 *)(yo + roff) = (f32x2){v0, v1};
  if (!wc7_arrive(cnt + g, 8u * K)) return;
  const G u8 *yb = (const G u8 *)y;
  u32 yo4 = j * 4u;
  float acc = 0.0f;
  for (u32 k = 0; k < K; k++) {
    acc = __builtin_fmaf(wt[k], *(const G float *)(yb + yo4), acc);
    yo4 += rows * 4u;
  }
  *(G float *)(ob + j * 4u) = res ? rv + acc : acc;
}

/* Prompt chunks: Y = W X for many tokens, by groups (the experts) or one
 * matrix. Group e = grid y: the pairs list[offs[e] .. offs[e + 1]) (list
 * NULL: one group, the pairs 0 .. np - 1); pair p reads the Q8 row
 * X + (p / xdiv) xs and writes the row Y + p ys (bytes), plus the row
 * res + p rs when res. Workgroup (grid x): GXT_RB rows; the pairs GXT_P at a
 * time, their Q8 rows copied to LDS once (each row of the workgroup reads
 * them from there). Per (row, pair) the arithmetic and order of ie_gexp
 * (nb <= 16: the half-wave rows) or of the row functions (else: one row per
 * wave, blocks l + 32 t): the values of decode. nb <= GXT_NBMAX. */
#define GXT_P 8u
#define GXT_RB 64u
#ifndef GXT_W
#define GXT_W 4u /* rows of a wave at a time */
#endif
#define GXT_NBMAX 128u
static LDS u8 gxt_x[GXT_P * GXT_NBMAX * 40u];
KERNEL ie_gexp_t(const G u32 *qw, const G u16 *qs, const G u8 *X, G u8 *Y, u32 rows, u32 nb, const G u32 *list,
                 const G u32 *offs, u32 np, u32 qwn, u32 qsn, u32 xs, u32 ys, u32 xdiv, u32 kind, const G u8 *res, u32 rs) {
  const u32 e = tokid(), l = lane(), wv = tid() >> 5, half = nb <= 16u, xb = 40u * nb, rb = wgid() * GXT_RB;
  const u32 p0 = list ? offs[e] : 0u, p1 = list ? offs[e + 1u] : np;
  if (p0 >= p1 || rb >= rows) return; /* the whole workgroup */
  u32 xso_ = xs, yso_ = ys, rso_ = rs;
  __asm__ volatile("" : "+v"(xso_), "+v"(yso_), "+v"(rso_));
  const G u32 *w = qw + (unsigned long)e * qwn;
  const G u16 *q = qs + (unsigned long)e * qsn;
  for (u32 pb = p0; pb < p1; pb += GXT_P) {
    const u32 nj = p1 - pb < GXT_P ? p1 - pb : GXT_P;
    u32 pid[GXT_P];
#pragma unroll
    for (u32 j = 0; j < GXT_P; j++) {
      const u32 pj = pb + (j < nj ? j : 0u);
      pid[j] = list ? list[pj] : pj;
    }
    barrier(); /* the previous pairs are done with gxt_x */
    for (u32 i = tid() * 16u; i < nj * xb; i += NT * 16u) {
      const u32 j = i / xb, o = i - j * xb;
      u32 pj = pid[0];
#pragma unroll
      for (u32 k = 1; k < GXT_P; k++) pj = j == k ? pid[k] : pj;
      *(LDSP u32x4 *)(gxt_x + i) = *(const G u32x4 *)(X + (unsigned long)(pj / xdiv) * xso_ + o);
    }
    barrier();
    /* GXT_W rows of a wave at a time (their weight loads in flight together) */
    const u32 nit = half ? GXT_RB / 16u : GXT_RB / 8u;
    for (u32 it = 0; it < nit; it += GXT_W) {
      u32 r[GXT_W];
#pragma unroll
      for (u32 k = 0; k < GXT_W; k++)
        r[k] = half ? rb + (wv + 8u * (it + k)) * 2u + (l >> 4) : rb + wv + 8u * (it + k);
      if ((half ? r[0] & ~1u : r[0]) >= rows) break; /* the whole wave */
      float acc[GXT_W][GXT_P];
#pragma unroll
      for (u32 k = 0; k < GXT_W; k++)
#pragma unroll
        for (u32 j = 0; j < GXT_P; j++) acc[k][j] = 0.0f;
      if (half) {
        const u32 b = l & 15u;
        if (b < nb)
#pragma unroll
          for (u32 k = 0; k < GXT_W; k++)
            if (r[k] < rows)
#pragma unroll
              for (u32 j = 0; j < GXT_P; j++)
                if (j < nj) acc[k][j] = gexp_block_l(0.0f, kind, w, q, gxt_x + j * xb, rows, nb, r[k], b);
#pragma unroll
        for (u32 k = 0; k < GXT_W; k++)
#pragma unroll
          for (u32 j = 0; j < GXT_P; j++) acc[k][j] = half_tree_f(acc[k][j]);
      } else {
        for (u32 t = 0; ie_lane_blk(l, t) < nb; t++)
#pragma unroll
          for (u32 k = 0; k < GXT_W; k++)
            if (r[k] < rows)
#pragma unroll
              for (u32 j = 0; j < GXT_P; j++)
                if (j < nj) acc[k][j] = gexp_block_l(acc[k][j], kind, w, q, gxt_x + j * xb, rows, nb, r[k], ie_lane_blk(l, t));
#pragma unroll
        for (u32 k = 0; k < GXT_W; k++)
#pragma unroll
          for (u32 j = 0; j < GXT_P; j++) acc[k][j] = wave_tree_f(acc[k][j]);
      }
#pragma unroll
      for (u32 k = 0; k < GXT_W; k++)
        if ((l & (half ? 15u : 31u)) == 0u && r[k] < rows)
#pragma unroll
          for (u32 j = 0; j < GXT_P; j++)
            if (j < nj) {
              const G float *rr = res ? (const G float *)(res + (unsigned long)pid[j] * rso_) : 0;
              ((G float *)(Y + (unsigned long)pid[j] * yso_))[r[k]] = epilogue(acc[k][j], r[k], 0, rr);
            }
    }
  }
}


/* ie_gexp_vt: small-T deduplicated 4-row/wave Q8/Q8T expert GEMV (P=4 pairs per pass, nb <= 64).
 * Grid ((rows + 63) / 64, n_exp), block 256. Loads weights once across nj <= 4 pairs (full 128B
 * cache-line bursts on IE_KIND_Q8T). Bitwise identical to ie_gexp_t / ie_gexp_gul / ie_gexp_dnl. */
static LDS u8 gvt_x[4u * 40u * 64u] __attribute__((aligned(16)));

KERNEL ie_gexp_vt(const G u32 *qw, const G u16 *qs, const G u8 *X, G u8 *Y, u32 rows, u32 nb, const G u32 *list,
                  const G u32 *offs, u32 np, u32 qwn, u32 qsn, u32 xs, u32 ys, u32 xdiv, u32 kind, const G u8 *res,
                  u32 rs) {
#pragma clang fp contract(off)
  const u32 e = tokid(), l = lane(), wv = tid() >> 5, rb = wgid() * 64u;
  const u32 p0 = list ? offs[e] : 0u, p1 = list ? offs[e + 1u] : np;
  if (p0 >= p1 || rb >= rows) return;
  const int tiled = kind == IE_KIND_Q8T;
  const u32 xb = 40u * nb;
  const G u32 *w = qw + (unsigned long)e * qwn;
  const G f16 *q = (const G f16 *)(qs + (unsigned long)e * qsn);

  for (u32 pb = p0; pb < p1; pb += 4u) {
    const u32 nj = p1 - pb < 4u ? p1 - pb : 4u;
    u32 pid[4];
#pragma unroll
    for (u32 j = 0; j < 4u; j++) {
      const u32 pj = pb + (j < nj ? j : 0u);
      pid[j] = list ? list[pj] : pj;
    }
    if (pb > p0) lbarrier();
    for (u32 i = tid() * 16u; i < nj * xb; i += NT * 16u) {
      const u32 j = i / xb, o = i - j * xb;
      u32 pj = pid[0];
#pragma unroll
      for (u32 k = 1u; k < 4u; k++) pj = j == k ? pid[k] : pj;
      *(LDSP u32x4 *)(gvt_x + i) = *(const G u32x4 *)(X + (unsigned long)(pj / xdiv) * xs + o);
    }
    lbarrier();

    if (nb <= 16u) {
      /* 2 half-waves per wave x 4 consecutive rows = 8 rows/wave = 64 rows/WG */
      const u32 b = l & 15u, hw = l >> 4;
      const u32 r0 = rb + wv * 8u + hw * 4u;
      if (r0 < rows) {
        u32x4 w0[4], w1[4];
        float sw[4];
        if (b < nb) {
#pragma unroll
          for (u32 k = 0; k < 4u; k++) {
            const u32 r = r0 + k < rows ? r0 + k : rows - 1u;
            const u32 bi = tiled ? ie_q8t_blk(r, b, nb) : ie_q8_dst_scale(r, b, nb);
            const G u32 *wp = w + (unsigned long)bi * 8u;
            w0[k] = *(const G u32x4 *)wp;
            w1[k] = *(const G u32x4 *)(wp + 4u);
            sw[k] = (float)q[bi];
          }
        }
        float acc[4][4];
#pragma unroll
        for (u32 k = 0; k < 4u; k++)
#pragma unroll
          for (u32 j = 0; j < 4u; j++) acc[k][j] = 0.0f;
        if (b < nb) {
#pragma unroll
          for (u32 j = 0; j < 4u; j++) {
            if (j >= nj) break;
            const LDSP u8 *ax = gvt_x + j * xb;
            const u32x4 a0 = *(const LDSP u32x4 *)(ax + b * 32u);
            const u32x4 a1 = *(const LDSP u32x4 *)(ax + b * 32u + 16u);
            const u32 av[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
            const float da = ((const LDSP float *)(ax + 32u * nb))[b];
            const Mem am = {av};
#pragma unroll
            for (u32 k = 0; k < 4u; k++) {
              const u32 wq[8] = {w0[k].x, w0[k].y, w0[k].z, w0[k].w, w1[k].x, w1[k].y, w1[k].z, w1[k].w};
              const Mem qm = {wq};
              acc[k][j] = (sw[k] * da) * (float)(int)ie_q8q8_block(qm, 0u, am, 0u);
            }
          }
        }
#pragma unroll
        for (u32 k = 0; k < 4u; k++) {
          const u32 r = r0 + k;
          if (r >= rows) break;
#pragma unroll
          for (u32 j = 0; j < 4u; j++) {
            if (j >= nj) break;
            float s = acc[k][j];
            s += shfl_xor_f(s, 8u);
            s += shfl_xor_f(s, 4u);
            s += shfl_xor_f(s, 2u);
            s += shfl_xor_f(s, 1u);
            if (b == 0u) {
              const G float *rr = res ? (const G float *)(res + (unsigned long)pid[j] * rs) : 0;
              ((G float *)(Y + (unsigned long)pid[j] * ys))[r] = epilogue(s, r, 0, rr);
            }
          }
        }
      }
    } else {
      /* 4 iterations x 2 consecutive rows/wave = 8 rows/wave = 64 rows/WG (low VGPRs, 16 waves) */
#pragma clang loop unroll(disable)
      for (u32 it = 0; it < 4u; it++) {
        const u32 r0 = rb + wv * 8u + it * 2u;
        if (r0 >= rows) break;
        float acc[2][4];
#pragma unroll
        for (u32 k = 0; k < 2u; k++)
#pragma unroll
          for (u32 j = 0; j < 4u; j++) acc[k][j] = 0.0f;
        for (u32 b = l; b < nb; b += 32u) {
          u32x4 w0[2], w1[2];
          float sw[2];
#pragma unroll
          for (u32 k = 0; k < 2u; k++) {
            const u32 r = r0 + k < rows ? r0 + k : rows - 1u;
            const u32 bi = tiled ? ie_q8t_blk(r, b, nb) : ie_q8_dst_scale(r, b, nb);
            const G u32 *wp = w + (unsigned long)bi * 8u;
            w0[k] = *(const G u32x4 *)wp;
            w1[k] = *(const G u32x4 *)(wp + 4u);
            sw[k] = (float)q[bi];
          }
#pragma unroll
          for (u32 j = 0; j < 4u; j++) {
            if (j >= nj) break;
            const LDSP u8 *ax = gvt_x + j * xb;
            const u32x4 a0 = *(const LDSP u32x4 *)(ax + b * 32u);
            const u32x4 a1 = *(const LDSP u32x4 *)(ax + b * 32u + 16u);
            const u32 av[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
            const float da = ((const LDSP float *)(ax + 32u * nb))[b];
            const Mem am = {av};
#pragma unroll
            for (u32 k = 0; k < 2u; k++) {
              const u32 wq[8] = {w0[k].x, w0[k].y, w0[k].z, w0[k].w, w1[k].x, w1[k].y, w1[k].z, w1[k].w};
              const Mem qm = {wq};
              acc[k][j] = acc[k][j] + (sw[k] * da) * (float)(int)ie_q8q8_block(qm, 0u, am, 0u);
            }
          }
        }
#pragma unroll
        for (u32 k = 0; k < 2u; k++) {
          const u32 r = r0 + k;
          if (r >= rows) break;
#pragma unroll
          for (u32 j = 0; j < 4u; j++) {
            if (j >= nj) break;
            const float s = wave_tree_f(acc[k][j]);
            if (l == 0u) {
              const G float *rr = res ? (const G float *)(res + (unsigned long)pid[j] * rs) : 0;
              ((G float *)(Y + (unsigned long)pid[j] * ys))[r] = epilogue(s, r, 0, rr);
            }
          }
        }
      }
    }
  }
}


/* decode-mk: High-MLP 8-token 1-pass fused expert gate/up + SwiGLU + Q8 quant (ie_gexp_vt_gul / _t).
 * Grid: (eff / 32, n_exp). Waves 0..3 = 32 gate rows, waves 4..7 = 32 up rows (ZERO 1.1 MB half-wave split!).
 * Each wave issues 8 x GX_WLD (global_load_b128) + 1 aligned f16x4 scale load per 4-row burst
 * (4 consecutive Q8T rows = 100% FULL 128-byte cache line per lane!). Handles ALL nj <= 8 tokens in ONE pass,
 * then parallel nj-wave SwiGLU + Q8 quant epilogue. 0-ULP BITWISE IDENTICAL to ie_gexp_vt + ie_swiglu! */
typedef _Float16 vt_f16x4 __attribute__((ext_vector_type(4)));
static LDS u32x4 vtg_a0[8][64];   /* 8,192 B */
static LDS u32x4 vtg_a1[8][64];   /* 8,192 B */
static LDS float vtg_da[8][64];   /* 2,048 B */
static LDS float vtg_gu[2][8][32]; /* 2,048 B -> 20,480 B total (3 WGs/WGP!) */

static inline __attribute__((always_inline)) void gexp_vt_gul_body(
    const G u32 *qw, const G u16 *qs, const G u8 *X, G u8 *Y, G u8 *MQ, u32 eff, u32 nb,
    const G u32 *list, const G u32 *offs, u32 qwn, u32 qsn, u32 xs, u32 gstr, u32 qstr, u32 xdiv, const int nt) {
#pragma clang fp contract(off)
  const u32 e = tokid(), j = wgid(), wv = tid() >> 5, l = lane();
  const u32 p0 = offs[e], p1 = offs[e + 1u];
  if (p0 >= p1) return;
  const u32 nblk = eff >> 5;
  const u32 gu = wv >> 2, wloc = wv & 3u;
  const u32 base_r = (gu ? eff : 0u) + 32u * j + wloc * 8u;
  const G u32 *w = qw + (unsigned long)e * qwn;
  const G f16 *q = (const G f16 *)(qs + (unsigned long)e * qsn);

  for (u32 pb = p0; pb < p1; pb += 8u) {
    const u32 nj = p1 - pb < 8u ? p1 - pb : 8u;
    if (pb > p0) lbarrier();
    if (wv < nj) {
      const u32 pj = list[pb + wv];
      const G u8 *xt = X + (unsigned long)(pj / xdiv) * xs;
      const G u32 *aw = (const G u32 *)xt;
      const G float *da = (const G float *)(xt + 32u * nb);
      if (l < nb) {
        vtg_a0[wv][l] = *(const G u32x4 *)(aw + l * 8u);
        vtg_a1[wv][l] = *(const G u32x4 *)(aw + l * 8u + 4u);
        vtg_da[wv][l] = da[l];
      }
      if (l + 32u < nb) {
        vtg_a0[wv][l + 32u] = *(const G u32x4 *)(aw + (l + 32u) * 8u);
        vtg_a1[wv][l + 32u] = *(const G u32x4 *)(aw + (l + 32u) * 8u + 4u);
        vtg_da[wv][l + 32u] = da[l + 32u];
      }
    }
    lbarrier();
    /* 2 passes x 4 consecutive Q8T rows = 8 rows/wave (128 B contiguous cache line per lane!) */
    for (u32 it = 0u; it < 2u; it++) {
      const u32 r0 = base_r + it * 4u;
      float acc[4][8];
#pragma unroll
      for (u32 k = 0u; k < 4u; k++)
#pragma unroll
        for (u32 m = 0u; m < 8u; m++) acc[k][m] = 0.0f;
      for (u32 b = l; b < nb; b += 32u) {
        const u32 bi0 = ie_q8t_blk(r0, b, nb);
        const G u32 *wp = w + (unsigned long)bi0 * 8ul;
        /* 8 x b128 back-to-back burst + 1 aligned f16x4 scale load */
        const vt_f16x4 s4 = *(const G vt_f16x4 *)(q + bi0);
        const u32x4 w00 = nt ? GX_WLD(wp)        : *(const G u32x4 *)(wp);
        const u32x4 w01 = nt ? GX_WLD(wp + 4u)   : *(const G u32x4 *)(wp + 4u);
        const u32x4 w10 = nt ? GX_WLD(wp + 8u)   : *(const G u32x4 *)(wp + 8u);
        const u32x4 w11 = nt ? GX_WLD(wp + 12u)  : *(const G u32x4 *)(wp + 12u);
        const u32x4 w20 = nt ? GX_WLD(wp + 16u)  : *(const G u32x4 *)(wp + 16u);
        const u32x4 w21 = nt ? GX_WLD(wp + 20u)  : *(const G u32x4 *)(wp + 20u);
        const u32x4 w30 = nt ? GX_WLD(wp + 24u)  : *(const G u32x4 *)(wp + 24u);
        const u32x4 w31 = nt ? GX_WLD(wp + 28u)  : *(const G u32x4 *)(wp + 28u);
        const float sw0 = (float)s4.x, sw1 = (float)s4.y, sw2 = (float)s4.z, sw3 = (float)s4.w;
#pragma unroll
        for (u32 m = 0u; m < 8u; m++) {
          if (m >= nj) break;
          const u32x4 a0 = vtg_a0[m][b], a1 = vtg_a1[m][b];
          const float da = vtg_da[m][b];
          u32 d0 = ie_dot4_ss(0u, w00.x, a0.x), d1 = ie_dot4_ss(0u, w10.x, a0.x);
          u32 d2 = ie_dot4_ss(0u, w20.x, a0.x), d3 = ie_dot4_ss(0u, w30.x, a0.x);
          d0 = ie_dot4_ss(d0, w00.y, a0.y); d1 = ie_dot4_ss(d1, w10.y, a0.y);
          d2 = ie_dot4_ss(d2, w20.y, a0.y); d3 = ie_dot4_ss(d3, w30.y, a0.y);
          d0 = ie_dot4_ss(d0, w00.z, a0.z); d1 = ie_dot4_ss(d1, w10.z, a0.z);
          d2 = ie_dot4_ss(d2, w20.z, a0.z); d3 = ie_dot4_ss(d3, w30.z, a0.z);
          d0 = ie_dot4_ss(d0, w00.w, a0.w); d1 = ie_dot4_ss(d1, w10.w, a0.w);
          d2 = ie_dot4_ss(d2, w20.w, a0.w); d3 = ie_dot4_ss(d3, w30.w, a0.w);
          d0 = ie_dot4_ss(d0, w01.x, a1.x); d1 = ie_dot4_ss(d1, w11.x, a1.x);
          d2 = ie_dot4_ss(d2, w21.x, a1.x); d3 = ie_dot4_ss(d3, w31.x, a1.x);
          d0 = ie_dot4_ss(d0, w01.y, a1.y); d1 = ie_dot4_ss(d1, w11.y, a1.y);
          d2 = ie_dot4_ss(d2, w21.y, a1.y); d3 = ie_dot4_ss(d3, w31.y, a1.y);
          d0 = ie_dot4_ss(d0, w01.z, a1.z); d1 = ie_dot4_ss(d1, w11.z, a1.z);
          d2 = ie_dot4_ss(d2, w21.z, a1.z); d3 = ie_dot4_ss(d3, w31.z, a1.z);
          d0 = ie_dot4_ss(d0, w01.w, a1.w); d1 = ie_dot4_ss(d1, w11.w, a1.w);
          d2 = ie_dot4_ss(d2, w21.w, a1.w); d3 = ie_dot4_ss(d3, w31.w, a1.w);
          acc[0][m] = acc[0][m] + (sw0 * da) * (float)(int)d0;
          acc[1][m] = acc[1][m] + (sw1 * da) * (float)(int)d1;
          acc[2][m] = acc[2][m] + (sw2 * da) * (float)(int)d2;
          acc[3][m] = acc[3][m] + (sw3 * da) * (float)(int)d3;
          if (m & 1u) __builtin_amdgcn_sched_barrier(0);
        }
      }
      const u32 c0 = wloc * 8u + it * 4u;
#pragma unroll
      for (u32 m = 0u; m < 8u; m++) {
        if (m >= nj) break;
        const float s0 = wave_tree_f(acc[0][m]);
        const float s1 = wave_tree_f(acc[1][m]);
        const float s2 = wave_tree_f(acc[2][m]);
        const float s3 = wave_tree_f(acc[3][m]);
        if (l == 0u) {
          vtg_gu[gu][m][c0 + 0u] = s0;
          vtg_gu[gu][m][c0 + 1u] = s1;
          vtg_gu[gu][m][c0 + 2u] = s2;
          vtg_gu[gu][m][c0 + 3u] = s3;
        }
      }
    }
    lbarrier();
    /* Parallel nj-wave SwiGLU + Q8 quant (1 wave per token, 0 bank conflicts!) */
    if (wv < nj) {
      const float v = moe_swiglu_v(vtg_gu[0][wv][l], vtg_gu[1][wv][l]);
      const u32 pj = list[pb + wv];
      if (Y) ((G float *)(Y + (unsigned long)pj * gstr))[32u * j + l] = v;
      quant_wave(v, j, MQ + (unsigned long)pj * qstr, nblk);
    }
  }
}

KERNEL ie_gexp_vt_gul(const G u32 *qw, const G u16 *qs, const G u8 *X, G u8 *Y, G u8 *MQ, u32 eff, u32 nb,
                      const G u32 *list, const G u32 *offs, u32 qwn, u32 qsn, u32 xs, u32 gstr, u32 qstr, u32 xdiv) {
  gexp_vt_gul_body(qw, qs, X, Y, MQ, eff, nb, list, offs, qwn, qsn, xs, gstr, qstr, xdiv, 1);
}
KERNEL ie_gexp_vt_gul_t(const G u32 *qw, const G u16 *qs, const G u8 *X, G u8 *Y, G u8 *MQ, u32 eff, u32 nb,
                        const G u32 *list, const G u32 *offs, u32 qwn, u32 qsn, u32 xs, u32 gstr, u32 qstr, u32 xdiv) {
  gexp_vt_gul_body(qw, qs, X, Y, MQ, eff, nb, list, offs, qwn, qsn, xs, gstr, qstr, xdiv, 0);
}

/* decode-mk: High-MLP 8-token 1-pass expert down GEMV for nb <= 16 (ie_gexp_vt_dn / _t).
 * Grid: ((rows + 63) / 64, n_exp). 2 half-waves x 4 consecutive Q8T rows = 8 rows/wave = 64 rows/WG.
 * ONE 8 x GX_WLD burst + 1 aligned f16x4 scale load (128 B full cache line per lane!), ALL nj <= 8 tokens
 * in ONE weight pass, 4,608 B LDS, DPP register-only half_tree_f. 0-ULP BITWISE IDENTICAL to ie_gexp_vt! */
static LDS u32x4 vtd_a0[8][16]; /* 2,048 B */
static LDS u32x4 vtd_a1[8][16]; /* 2,048 B */
static LDS float vtd_da[8][16]; /*   512 B -> 4,608 B total */

static inline __attribute__((always_inline)) void gexp_vt_dn_body(
    const G u32 *qw, const G u16 *qs, const G u8 *X, G u8 *Y, u32 rows, u32 nb,
    const G u32 *list, const G u32 *offs, u32 qwn, u32 qsn, u32 xs, u32 ys, u32 xdiv, const int nt) {
#pragma clang fp contract(off)
  const u32 e = tokid(), wv = tid() >> 5, l = lane(), rb = wgid() * 64u;
  const u32 p0 = offs[e], p1 = offs[e + 1u];
  if (p0 >= p1 || rb >= rows) return;
  const u32 b = l & 15u, hw = l >> 4;
  const u32 r0 = rb + wv * 8u + hw * 4u;
  const G u32 *w = qw + (unsigned long)e * qwn;
  const G f16 *q = (const G f16 *)(qs + (unsigned long)e * qsn);

  for (u32 pb = p0; pb < p1; pb += 8u) {
    const u32 nj = p1 - pb < 8u ? p1 - pb : 8u;
    if (pb > p0) lbarrier();
    if (wv < nj && l < nb) {
      const u32 pj = list[pb + wv];
      const G u8 *xt = X + (unsigned long)(pj / xdiv) * xs;
      const G u32 *aw = (const G u32 *)xt;
      const G float *da = (const G float *)(xt + 32u * nb);
      vtd_a0[wv][l] = *(const G u32x4 *)(aw + l * 8u);
      vtd_a1[wv][l] = *(const G u32x4 *)(aw + l * 8u + 4u);
      vtd_da[wv][l] = da[l];
    }
    lbarrier();
    if (r0 < rows) {
      const int okb = b < nb;
      const u32 bb = okb ? b : 0u;
      const u32 bi0 = ie_q8t_blk(r0, bb, nb);
      const G u32 *wp = w + (unsigned long)bi0 * 8ul;
      const vt_f16x4 s4 = *(const G vt_f16x4 *)(q + bi0);
      const u32x4 w00 = nt ? GX_WLD(wp)        : *(const G u32x4 *)(wp);
      const u32x4 w01 = nt ? GX_WLD(wp + 4u)   : *(const G u32x4 *)(wp + 4u);
      const u32x4 w10 = nt ? GX_WLD(wp + 8u)   : *(const G u32x4 *)(wp + 8u);
      const u32x4 w11 = nt ? GX_WLD(wp + 12u)  : *(const G u32x4 *)(wp + 12u);
      const u32x4 w20 = nt ? GX_WLD(wp + 16u)  : *(const G u32x4 *)(wp + 16u);
      const u32x4 w21 = nt ? GX_WLD(wp + 20u)  : *(const G u32x4 *)(wp + 20u);
      const u32x4 w30 = nt ? GX_WLD(wp + 24u)  : *(const G u32x4 *)(wp + 24u);
      const u32x4 w31 = nt ? GX_WLD(wp + 28u)  : *(const G u32x4 *)(wp + 28u);
      const float sw0 = (float)s4.x, sw1 = (float)s4.y, sw2 = (float)s4.z, sw3 = (float)s4.w;
#pragma unroll
      for (u32 m = 0u; m < 8u; m++) {
        if (m >= nj) break;
        const u32x4 a0 = vtd_a0[m][bb], a1 = vtd_a1[m][bb];
        const float da = vtd_da[m][bb];
        u32 d0 = ie_dot4_ss(0u, w00.x, a0.x), d1 = ie_dot4_ss(0u, w10.x, a0.x);
        u32 d2 = ie_dot4_ss(0u, w20.x, a0.x), d3 = ie_dot4_ss(0u, w30.x, a0.x);
        d0 = ie_dot4_ss(d0, w00.y, a0.y); d1 = ie_dot4_ss(d1, w10.y, a0.y);
        d2 = ie_dot4_ss(d2, w20.y, a0.y); d3 = ie_dot4_ss(d3, w30.y, a0.y);
        d0 = ie_dot4_ss(d0, w00.z, a0.z); d1 = ie_dot4_ss(d1, w10.z, a0.z);
        d2 = ie_dot4_ss(d2, w20.z, a0.z); d3 = ie_dot4_ss(d3, w30.z, a0.z);
        d0 = ie_dot4_ss(d0, w00.w, a0.w); d1 = ie_dot4_ss(d1, w10.w, a0.w);
        d2 = ie_dot4_ss(d2, w20.w, a0.w); d3 = ie_dot4_ss(d3, w30.w, a0.w);
        d0 = ie_dot4_ss(d0, w01.x, a1.x); d1 = ie_dot4_ss(d1, w11.x, a1.x);
        d2 = ie_dot4_ss(d2, w21.x, a1.x); d3 = ie_dot4_ss(d3, w31.x, a1.x);
        d0 = ie_dot4_ss(d0, w01.y, a1.y); d1 = ie_dot4_ss(d1, w11.y, a1.y);
        d2 = ie_dot4_ss(d2, w21.y, a1.y); d3 = ie_dot4_ss(d3, w31.y, a1.y);
        d0 = ie_dot4_ss(d0, w01.z, a1.z); d1 = ie_dot4_ss(d1, w11.z, a1.z);
        d2 = ie_dot4_ss(d2, w21.z, a1.z); d3 = ie_dot4_ss(d3, w31.z, a1.z);
        d0 = ie_dot4_ss(d0, w01.w, a1.w); d1 = ie_dot4_ss(d1, w11.w, a1.w);
        d2 = ie_dot4_ss(d2, w21.w, a1.w); d3 = ie_dot4_ss(d3, w31.w, a1.w);
        const float s0 = half_tree_f(okb ? (sw0 * da) * (float)(int)d0 : 0.0f);
        const float s1 = half_tree_f(okb ? (sw1 * da) * (float)(int)d1 : 0.0f);
        const float s2 = half_tree_f(okb ? (sw2 * da) * (float)(int)d2 : 0.0f);
        const float s3 = half_tree_f(okb ? (sw3 * da) * (float)(int)d3 : 0.0f);
        if (b == 0u) {
          G float *yo = (G float *)(Y + (unsigned long)list[pb + m] * ys) + r0;
          *(G f32x4 *)yo = (f32x4){s0, s1, s2, s3};
        }
      }
    }
  }
}

KERNEL ie_gexp_vt_dn(const G u32 *qw, const G u16 *qs, const G u8 *X, G u8 *Y, u32 rows, u32 nb,
                     const G u32 *list, const G u32 *offs, u32 qwn, u32 qsn, u32 xs, u32 ys, u32 xdiv) {
  gexp_vt_dn_body(qw, qs, X, Y, rows, nb, list, offs, qwn, qsn, xs, ys, xdiv, 1);
}
KERNEL ie_gexp_vt_dn_t(const G u32 *qw, const G u16 *qs, const G u8 *X, G u8 *Y, u32 rows, u32 nb,
                       const G u32 *list, const G u32 *offs, u32 qwn, u32 qsn, u32 xs, u32 ys, u32 xdiv) {
  gexp_vt_dn_body(qw, qs, X, Y, rows, nb, list, offs, qwn, qsn, xs, ys, xdiv, 0);
}

/* decode-mk: Compact-LPT active-expert 4-row gate/up+SwiGLU+Q8 (IE_MOE_VT_ACT=1/3, 0-ULP exact vs ie_gexp_vt_gul_t).
 * Grid: (eff / 32, min(n_exp, T * K)): 2x-16x fewer WGs, 0 empty-WG holes, heaviest experts launched first! */
KERNEL ie_gexp_vt_gul_c(const G u32 *qw, const G u16 *qs, const G u8 *X, G u8 *Y, G u8 *MQ, u32 eff, u32 nb,
                        const G u32 *list, const G u32 *offs, const G u32 *act_exp, const G u32 *act_cnt,
                        u32 qwn, u32 qsn, u32 xs, u32 gstr, u32 qstr, u32 xdiv) {
#pragma clang fp contract(off)
  const u32 n_act = act_cnt[0], idx = tokid();
  if (idx >= n_act) return;
  const u32 e = act_exp[idx], j = wgid(), wv = tid() >> 5, l = lane();
  const u32 p0 = offs[e], p1 = offs[e + 1u];
  if (p0 >= p1) return;
  const u32 nblk = eff >> 5;
  const u32 gu = wv >> 2, wloc = wv & 3u;
  const u32 base_r = (gu ? eff : 0u) + 32u * j + wloc * 8u;
  const G u32 *w = qw + (unsigned long)e * qwn;
  const G f16 *q = (const G f16 *)(qs + (unsigned long)e * qsn);

  for (u32 pb = p0; pb < p1; pb += 8u) {
    const u32 nj = p1 - pb < 8u ? p1 - pb : 8u;
    if (pb > p0) lbarrier();
    if (wv < nj) {
      const u32 pj = list[pb + wv];
      const G u8 *xt = X + (unsigned long)(pj / xdiv) * xs;
      const G u32 *aw = (const G u32 *)xt;
      const G float *da = (const G float *)(xt + 32u * nb);
      if (l < nb) {
        vtg_a0[wv][l] = *(const G u32x4 *)(aw + l * 8u);
        vtg_a1[wv][l] = *(const G u32x4 *)(aw + l * 8u + 4u);
        vtg_da[wv][l] = da[l];
      }
      if (l + 32u < nb) {
        vtg_a0[wv][l + 32u] = *(const G u32x4 *)(aw + (l + 32u) * 8u);
        vtg_a1[wv][l + 32u] = *(const G u32x4 *)(aw + (l + 32u) * 8u + 4u);
        vtg_da[wv][l + 32u] = da[l + 32u];
      }
    }
    lbarrier();
    for (u32 it = 0u; it < 2u; it++) {
      const u32 r0 = base_r + it * 4u;
      float acc[4][8];
#pragma unroll
      for (u32 k = 0u; k < 4u; k++)
#pragma unroll
        for (u32 m = 0u; m < 8u; m++) acc[k][m] = 0.0f;
      for (u32 b = l; b < nb; b += 32u) {
        const u32 bi0 = ie_q8t_blk(r0, b, nb);
        const G u32 *wp = w + (unsigned long)bi0 * 8ul;
        const vt_f16x4 s4 = *(const G vt_f16x4 *)(q + bi0);
        const u32x4 w00 = *(const G u32x4 *)(wp);
        const u32x4 w01 = *(const G u32x4 *)(wp + 4u);
        const u32x4 w10 = *(const G u32x4 *)(wp + 8u);
        const u32x4 w11 = *(const G u32x4 *)(wp + 12u);
        const u32x4 w20 = *(const G u32x4 *)(wp + 16u);
        const u32x4 w21 = *(const G u32x4 *)(wp + 20u);
        const u32x4 w30 = *(const G u32x4 *)(wp + 24u);
        const u32x4 w31 = *(const G u32x4 *)(wp + 28u);
        const float sw0 = (float)s4.x, sw1 = (float)s4.y, sw2 = (float)s4.z, sw3 = (float)s4.w;
#pragma unroll
        for (u32 m = 0u; m < 8u; m++) {
          if (m >= nj) break;
          const u32x4 a0 = vtg_a0[m][b], a1 = vtg_a1[m][b];
          const float da = vtg_da[m][b];
          u32 d0 = ie_dot4_ss(0u, w00.x, a0.x), d1 = ie_dot4_ss(0u, w10.x, a0.x);
          u32 d2 = ie_dot4_ss(0u, w20.x, a0.x), d3 = ie_dot4_ss(0u, w30.x, a0.x);
          d0 = ie_dot4_ss(d0, w00.y, a0.y); d1 = ie_dot4_ss(d1, w10.y, a0.y);
          d2 = ie_dot4_ss(d2, w20.y, a0.y); d3 = ie_dot4_ss(d3, w30.y, a0.y);
          d0 = ie_dot4_ss(d0, w00.z, a0.z); d1 = ie_dot4_ss(d1, w10.z, a0.z);
          d2 = ie_dot4_ss(d2, w20.z, a0.z); d3 = ie_dot4_ss(d3, w30.z, a0.z);
          d0 = ie_dot4_ss(d0, w00.w, a0.w); d1 = ie_dot4_ss(d1, w10.w, a0.w);
          d2 = ie_dot4_ss(d2, w20.w, a0.w); d3 = ie_dot4_ss(d3, w30.w, a0.w);
          d0 = ie_dot4_ss(d0, w01.x, a1.x); d1 = ie_dot4_ss(d1, w11.x, a1.x);
          d2 = ie_dot4_ss(d2, w21.x, a1.x); d3 = ie_dot4_ss(d3, w31.x, a1.x);
          d0 = ie_dot4_ss(d0, w01.y, a1.y); d1 = ie_dot4_ss(d1, w11.y, a1.y);
          d2 = ie_dot4_ss(d2, w21.y, a1.y); d3 = ie_dot4_ss(d3, w31.y, a1.y);
          d0 = ie_dot4_ss(d0, w01.z, a1.z); d1 = ie_dot4_ss(d1, w11.z, a1.z);
          d2 = ie_dot4_ss(d2, w21.z, a1.z); d3 = ie_dot4_ss(d3, w31.z, a1.z);
          d0 = ie_dot4_ss(d0, w01.w, a1.w); d1 = ie_dot4_ss(d1, w11.w, a1.w);
          d2 = ie_dot4_ss(d2, w21.w, a1.w); d3 = ie_dot4_ss(d3, w31.w, a1.w);
          acc[0][m] = acc[0][m] + (sw0 * da) * (float)(int)d0;
          acc[1][m] = acc[1][m] + (sw1 * da) * (float)(int)d1;
          acc[2][m] = acc[2][m] + (sw2 * da) * (float)(int)d2;
          acc[3][m] = acc[3][m] + (sw3 * da) * (float)(int)d3;
          if (m & 1u) __builtin_amdgcn_sched_barrier(0);
        }
      }
      const u32 c0 = wloc * 8u + it * 4u;
#pragma unroll
      for (u32 m = 0u; m < 8u; m++) {
        if (m >= nj) break;
        const float s0 = wave_tree_f(acc[0][m]);
        const float s1 = wave_tree_f(acc[1][m]);
        const float s2 = wave_tree_f(acc[2][m]);
        const float s3 = wave_tree_f(acc[3][m]);
        if (l == 0u) {
          vtg_gu[gu][m][c0 + 0u] = s0;
          vtg_gu[gu][m][c0 + 1u] = s1;
          vtg_gu[gu][m][c0 + 2u] = s2;
          vtg_gu[gu][m][c0 + 3u] = s3;
        }
      }
    }
    lbarrier();
    if (wv < nj) {
      const float v = moe_swiglu_v(vtg_gu[0][wv][l], vtg_gu[1][wv][l]);
      const u32 pj = list[pb + wv];
      if (Y) ((G float *)(Y + (unsigned long)pj * gstr))[32u * j + l] = v;
      quant_wave(v, j, MQ + (unsigned long)pj * qstr, nblk);
    }
  }
}

/* decode-mk: High-occupancy 2-row FULL-nb=64 8x-b128 compact-LPT gate/up+SwiGLU+Q8 for T=2..8 (IE_MOE_VT_ACT=2).
 * Zero acc[4][8] array -> ~70v/w=16 + 20,480 B LDS = 2 WGs/CU (16 waves/CU, 2x occupancy of gul_t!), 0-ULP exact! */
typedef _Float16 vt_f16x2 __attribute__((ext_vector_type(2)));

KERNEL ie_gexp_vt_gul_act8(const G u32 *qw, const G u16 *qs, const G u8 *X, G u8 *Y, G u8 *MQ, u32 eff, u32 nb,
                           const G u32 *list, const G u32 *offs, const G u32 *act_exp, const G u32 *act_cnt,
                           u32 qwn, u32 qsn, u32 xs, u32 gstr, u32 qstr, u32 xdiv) {
#pragma clang fp contract(off)
  const u32 n_act = act_cnt[0], idx = tokid();
  if (idx >= n_act) return;
  const u32 e = act_exp[idx], j = wgid(), wv = tid() >> 5, l = lane();
  const u32 p0 = offs[e], p1 = offs[e + 1u];
  if (p0 >= p1) return;
  const u32 nblk = eff >> 5;
  const u32 gu = wv >> 2, wloc = wv & 3u;
  const u32 base_r0 = (gu ? eff : 0u) + 32u * j;
  const G u32 *w = qw + (unsigned long)e * qwn;
  const G f16 *q = (const G f16 *)(qs + (unsigned long)e * qsn);
  const int ok0 = l < nb, ok1 = l + 32u < nb;
  const u32 b0_idx = ok0 ? l : 0u, b1_idx = ok1 ? l + 32u : 0u;

  for (u32 pb = p0; pb < p1; pb += 8u) {
    const u32 nj = p1 - pb < 8u ? p1 - pb : 8u;
    if (pb > p0) lbarrier();
    if (wv < nj) {
      const u32 pj = list[pb + wv];
      const G u8 *xt = X + (unsigned long)(pj / xdiv) * xs;
      const G u32 *aw = (const G u32 *)xt;
      const G float *da = (const G float *)(xt + 32u * nb);
      if (ok0) {
        vtg_a0[wv][l] = *(const G u32x4 *)(aw + l * 8u);
        vtg_a1[wv][l] = *(const G u32x4 *)(aw + l * 8u + 4u);
        vtg_da[wv][l] = da[l];
      }
      if (ok1) {
        vtg_a0[wv][l + 32u] = *(const G u32x4 *)(aw + (l + 32u) * 8u);
        vtg_a1[wv][l + 32u] = *(const G u32x4 *)(aw + (l + 32u) * 8u + 4u);
        vtg_da[wv][l + 32u] = da[l + 32u];
      }
    }
    lbarrier();
    for (u32 it = 0u; it < 4u; it++) {
      const u32 c0 = it * 8u + wloc * 2u;
      const u32 r0 = base_r0 + c0;
      const u32 bi0 = ie_q8t_blk(r0, b0_idx, nb);
      const u32 bi1 = ie_q8t_blk(r0, b1_idx, nb);
      const G u32 *wp0 = w + (unsigned long)bi0 * 8ul;
      const G u32 *wp1 = w + (unsigned long)bi1 * 8ul;
      const vt_f16x2 s0 = *(const G vt_f16x2 *)(q + bi0);
      const vt_f16x2 s1 = *(const G vt_f16x2 *)(q + bi1);
      const u32x4 w00a = *(const G u32x4 *)(wp0);
      const u32x4 w01a = *(const G u32x4 *)(wp0 + 4u);
      const u32x4 w00b = *(const G u32x4 *)(wp0 + 8u);
      const u32x4 w01b = *(const G u32x4 *)(wp0 + 12u);
      const u32x4 w10a = *(const G u32x4 *)(wp1);
      const u32x4 w11a = *(const G u32x4 *)(wp1 + 4u);
      const u32x4 w10b = *(const G u32x4 *)(wp1 + 8u);
      const u32x4 w11b = *(const G u32x4 *)(wp1 + 12u);
      const float sw0a = (float)s0.x, sw0b = (float)s0.y;
      const float sw1a = (float)s1.x, sw1b = (float)s1.y;
#pragma clang loop unroll(disable)
      for (u32 m = 0u; m < nj; m++) {
        const u32x4 a0 = vtg_a0[m][b0_idx], a1 = vtg_a1[m][b0_idx];
        const u32x4 b0v = vtg_a0[m][b1_idx], b1v = vtg_a1[m][b1_idx];
        const float da0 = vtg_da[m][b0_idx], da1 = vtg_da[m][b1_idx];
        u32 d0a = ie_dot4_ss(0u, w00a.x, a0.x), d0b = ie_dot4_ss(0u, w00b.x, a0.x);
        d0a = ie_dot4_ss(d0a, w00a.y, a0.y); d0b = ie_dot4_ss(d0b, w00b.y, a0.y);
        d0a = ie_dot4_ss(d0a, w00a.z, a0.z); d0b = ie_dot4_ss(d0b, w00b.z, a0.z);
        d0a = ie_dot4_ss(d0a, w00a.w, a0.w); d0b = ie_dot4_ss(d0b, w00b.w, a0.w);
        d0a = ie_dot4_ss(d0a, w01a.x, a1.x); d0b = ie_dot4_ss(d0b, w01b.x, a1.x);
        d0a = ie_dot4_ss(d0a, w01a.y, a1.y); d0b = ie_dot4_ss(d0b, w01b.y, a1.y);
        d0a = ie_dot4_ss(d0a, w01a.z, a1.z); d0b = ie_dot4_ss(d0b, w01b.z, a1.z);
        d0a = ie_dot4_ss(d0a, w01a.w, a1.w); d0b = ie_dot4_ss(d0b, w01b.w, a1.w);
        const float va = ok0 ? (0.0f + (sw0a * da0) * (float)(int)d0a) : 0.0f;
        const float vb = ok0 ? (0.0f + (sw0b * da0) * (float)(int)d0b) : 0.0f;
        u32 d1a = ie_dot4_ss(0u, w10a.x, b0v.x), d1b = ie_dot4_ss(0u, w10b.x, b0v.x);
        d1a = ie_dot4_ss(d1a, w10a.y, b0v.y); d1b = ie_dot4_ss(d1b, w10b.y, b0v.y);
        d1a = ie_dot4_ss(d1a, w10a.z, b0v.z); d1b = ie_dot4_ss(d1b, w10b.z, b0v.z);
        d1a = ie_dot4_ss(d1a, w10a.w, b0v.w); d1b = ie_dot4_ss(d1b, w10b.w, b0v.w);
        d1a = ie_dot4_ss(d1a, w11a.x, b1v.x); d1b = ie_dot4_ss(d1b, w11b.x, b1v.x);
        d1a = ie_dot4_ss(d1a, w11a.y, b1v.y); d1b = ie_dot4_ss(d1b, w11b.y, b1v.y);
        d1a = ie_dot4_ss(d1a, w11a.z, b1v.z); d1b = ie_dot4_ss(d1b, w11b.z, b1v.z);
        d1a = ie_dot4_ss(d1a, w11a.w, b1v.w); d1b = ie_dot4_ss(d1b, w11b.w, b1v.w);
        const float sa = wave_tree_f(ok1 ? (va + (sw1a * da1) * (float)(int)d1a) : va);
        const float sb = wave_tree_f(ok1 ? (vb + (sw1b * da1) * (float)(int)d1b) : vb);
        if (l == 0u) {
          vtg_gu[gu][m][c0 + 0u] = sa;
          vtg_gu[gu][m][c0 + 1u] = sb;
        }
      }
    }
    lbarrier();
    if (wv < nj) {
      const float v = moe_swiglu_v(vtg_gu[0][wv][l], vtg_gu[1][wv][l]);
      const u32 pj = list[pb + wv];
      if (Y) ((G float *)(Y + (unsigned long)pj * gstr))[32u * j + l] = v;
      quant_wave(v, j, MQ + (unsigned long)pj * qstr, nblk);
    }
  }
}

/* decode-mk: 1-Pass T=9..16 2-row FULL-nb=64 8x-b128 compact-LPT gate/up+SwiGLU+Q8 (IE_MOE_VT_ACT=2/3).
 * Reuses xt16_a0/a1/da (36,864 B) + vtg16_gu[2][16][32] (4,096 B) = 40,960 B LDS, ~70v/w=16:
 * eliminates 100% of second weight reloads on nj=9..16 experts at T=9..16! 0-ULP BITWISE EXACT! */
static LDS float vtg16_gu[2][16][32]; /* 4,096 B */

KERNEL ie_gexp_vt_gul_act16(const G u32 *qw, const G u16 *qs, const G u8 *X, G u8 *Y, G u8 *MQ, u32 eff, u32 nb,
                            const G u32 *list, const G u32 *offs, const G u32 *act_exp, const G u32 *act_cnt,
                            u32 qwn, u32 qsn, u32 xs, u32 gstr, u32 qstr, u32 xdiv) {
#pragma clang fp contract(off)
  const u32 n_act = act_cnt[0], idx = tokid();
  if (idx >= n_act) return;
  const u32 e = act_exp[idx], j = wgid(), wv = tid() >> 5, l = lane();
  const u32 p0 = offs[e], p1 = offs[e + 1u];
  if (p0 >= p1) return;
  const u32 nblk = eff >> 5;
  const u32 gu = wv >> 2, wloc = wv & 3u;
  const u32 base_r0 = (gu ? eff : 0u) + 32u * j;
  const G u32 *w = qw + (unsigned long)e * qwn;
  const G f16 *q = (const G f16 *)(qs + (unsigned long)e * qsn);
  const int ok0 = l < nb, ok1 = l + 32u < nb;
  const u32 b0_idx = ok0 ? l : 0u, b1_idx = ok1 ? l + 32u : 0u;

  for (u32 pb = p0; pb < p1; pb += 16u) {
    const u32 nj = p1 - pb < 16u ? p1 - pb : 16u;
    if (pb > p0) lbarrier();
    for (u32 m = wv; m < nj; m += 8u) {
      const u32 pj = list[pb + m];
      const G u8 *xt = X + (unsigned long)(pj / xdiv) * xs;
      const G u32 *aw = (const G u32 *)xt;
      const G float *da = (const G float *)(xt + 32u * nb);
      if (ok0) {
        xt16_a0[m][l] = *(const G u32x4 *)(aw + l * 8u);
        xt16_a1[m][l] = *(const G u32x4 *)(aw + l * 8u + 4u);
        xt16_da[m][l] = da[l];
      }
      if (ok1) {
        xt16_a0[m][l + 32u] = *(const G u32x4 *)(aw + (l + 32u) * 8u);
        xt16_a1[m][l + 32u] = *(const G u32x4 *)(aw + (l + 32u) * 8u + 4u);
        xt16_da[m][l + 32u] = da[l + 32u];
      }
    }
    lbarrier();
    for (u32 it = 0u; it < 4u; it++) {
      const u32 c0 = it * 8u + wloc * 2u;
      const u32 r0 = base_r0 + c0;
      const u32 bi0 = ie_q8t_blk(r0, b0_idx, nb);
      const u32 bi1 = ie_q8t_blk(r0, b1_idx, nb);
      const G u32 *wp0 = w + (unsigned long)bi0 * 8ul;
      const G u32 *wp1 = w + (unsigned long)bi1 * 8ul;
      const vt_f16x2 s0 = *(const G vt_f16x2 *)(q + bi0);
      const vt_f16x2 s1 = *(const G vt_f16x2 *)(q + bi1);
      const u32x4 w00a = *(const G u32x4 *)(wp0);
      const u32x4 w01a = *(const G u32x4 *)(wp0 + 4u);
      const u32x4 w00b = *(const G u32x4 *)(wp0 + 8u);
      const u32x4 w01b = *(const G u32x4 *)(wp0 + 12u);
      const u32x4 w10a = *(const G u32x4 *)(wp1);
      const u32x4 w11a = *(const G u32x4 *)(wp1 + 4u);
      const u32x4 w10b = *(const G u32x4 *)(wp1 + 8u);
      const u32x4 w11b = *(const G u32x4 *)(wp1 + 12u);
      const float sw0a = (float)s0.x, sw0b = (float)s0.y;
      const float sw1a = (float)s1.x, sw1b = (float)s1.y;
#pragma clang loop unroll(disable)
      for (u32 m = 0u; m < nj; m++) {
        const u32x4 a0 = xt16_a0[m][b0_idx], a1 = xt16_a1[m][b0_idx];
        const u32x4 b0v = xt16_a0[m][b1_idx], b1v = xt16_a1[m][b1_idx];
        const float da0 = xt16_da[m][b0_idx], da1 = xt16_da[m][b1_idx];
        u32 d0a = ie_dot4_ss(0u, w00a.x, a0.x), d0b = ie_dot4_ss(0u, w00b.x, a0.x);
        d0a = ie_dot4_ss(d0a, w00a.y, a0.y); d0b = ie_dot4_ss(d0b, w00b.y, a0.y);
        d0a = ie_dot4_ss(d0a, w00a.z, a0.z); d0b = ie_dot4_ss(d0b, w00b.z, a0.z);
        d0a = ie_dot4_ss(d0a, w00a.w, a0.w); d0b = ie_dot4_ss(d0b, w00b.w, a0.w);
        d0a = ie_dot4_ss(d0a, w01a.x, a1.x); d0b = ie_dot4_ss(d0b, w01b.x, a1.x);
        d0a = ie_dot4_ss(d0a, w01a.y, a1.y); d0b = ie_dot4_ss(d0b, w01b.y, a1.y);
        d0a = ie_dot4_ss(d0a, w01a.z, a1.z); d0b = ie_dot4_ss(d0b, w01b.z, a1.z);
        d0a = ie_dot4_ss(d0a, w01a.w, a1.w); d0b = ie_dot4_ss(d0b, w01b.w, a1.w);
        const float va = ok0 ? (0.0f + (sw0a * da0) * (float)(int)d0a) : 0.0f;
        const float vb = ok0 ? (0.0f + (sw0b * da0) * (float)(int)d0b) : 0.0f;
        u32 d1a = ie_dot4_ss(0u, w10a.x, b0v.x), d1b = ie_dot4_ss(0u, w10b.x, b0v.x);
        d1a = ie_dot4_ss(d1a, w10a.y, b0v.y); d1b = ie_dot4_ss(d1b, w10b.y, b0v.y);
        d1a = ie_dot4_ss(d1a, w10a.z, b0v.z); d1b = ie_dot4_ss(d1b, w10b.z, b0v.z);
        d1a = ie_dot4_ss(d1a, w10a.w, b0v.w); d1b = ie_dot4_ss(d1b, w10b.w, b0v.w);
        d1a = ie_dot4_ss(d1a, w11a.x, b1v.x); d1b = ie_dot4_ss(d1b, w11b.x, b1v.x);
        d1a = ie_dot4_ss(d1a, w11a.y, b1v.y); d1b = ie_dot4_ss(d1b, w11b.y, b1v.y);
        d1a = ie_dot4_ss(d1a, w11a.z, b1v.z); d1b = ie_dot4_ss(d1b, w11b.z, b1v.z);
        d1a = ie_dot4_ss(d1a, w11a.w, b1v.w); d1b = ie_dot4_ss(d1b, w11b.w, b1v.w);
        const float sa = wave_tree_f(ok1 ? (va + (sw1a * da1) * (float)(int)d1a) : va);
        const float sb = wave_tree_f(ok1 ? (vb + (sw1b * da1) * (float)(int)d1b) : vb);
        if (l == 0u) {
          vtg16_gu[gu][m][c0 + 0u] = sa;
          vtg16_gu[gu][m][c0 + 1u] = sb;
        }
      }
    }
    lbarrier();
    for (u32 m = wv; m < nj; m += 8u) {
      const float v = moe_swiglu_v(vtg16_gu[0][m][l], vtg16_gu[1][m][l]);
      const u32 pj = list[pb + m];
      if (Y) ((G float *)(Y + (unsigned long)pj * gstr))[32u * j + l] = v;
      quant_wave(v, j, MQ + (unsigned long)pj * qstr, nblk);
    }
  }
}

/* decode-mk: Fused 1-Pass T=2..16 Compact-LPT Expert Down + OP_MOE_SUM (IE_MOE_VT_ACT >= 1, -40 launches/step!).
 * Grid: ((rows + 63) / 64, min(n_exp, T * K)), 9,216 B LDS (7 WGs/CU, w=16!), ZERO weight reload for nj=9..16,
 * moe_arrive(cnt + g, n_act) + 256-thread 1-pass L2-resident reduction (16 f32x4 x 16 tokens). 0-ULP BITWISE EXACT! */
static LDS u32x4 vtd16_a0[16][16]; /* 4,096 B */
static LDS u32x4 vtd16_a1[16][16]; /* 4,096 B */
static LDS float vtd16_da[16][16]; /* 1,024 B -> 9,216 B total */

KERNEL ie_gexp_vt_dn_sum(const G u32 *qw, const G u16 *qs, const G u8 *X, G u8 *Y, u32 rows, u32 nb,
                         const G u32 *list, const G u32 *offs, const G u32 *act_exp, const G u32 *act_cnt,
                         u32 qwn, u32 qsn, u32 xs, u32 ys, u32 xdiv,
                         G float *out, const G u32 *route, const G float *res, const G float *sg_vec,
                         u32 K, u32 T, u32 y_tok_s, u32 os, u32 rts, u32 rs, G u32 *cnt) {
#pragma clang fp contract(off)
  const u32 n_act = act_cnt[0], idx = tokid(), g = wgid(), t0 = tid(), wv = t0 >> 5, l = lane(), rb = g * 64u;
  if (idx >= n_act || rb >= rows) return;
  const u32 e = act_exp[idx];
  const u32 p0 = offs[e], p1 = offs[e + 1u];
  if (p0 < p1) {
    const u32 b = l & 15u, hw = l >> 4;
    const u32 r0 = rb + wv * 8u + hw * 4u;
    const G u32 *w = qw + (unsigned long)e * qwn;
    const G f16 *q = (const G f16 *)(qs + (unsigned long)e * qsn);
    for (u32 pb = p0; pb < p1; pb += 16u) {
      const u32 nj = p1 - pb < 16u ? p1 - pb : 16u;
      if (pb > p0) lbarrier();
      for (u32 m = wv; m < nj; m += 8u) {
        if (l < nb) {
          const u32 pj = list[pb + m];
          const G u8 *xt = X + (unsigned long)(pj / xdiv) * xs;
          const G u32 *aw = (const G u32 *)xt;
          const G float *da = (const G float *)(xt + 32u * nb);
          vtd16_a0[m][l] = *(const G u32x4 *)(aw + l * 8u);
          vtd16_a1[m][l] = *(const G u32x4 *)(aw + l * 8u + 4u);
          vtd16_da[m][l] = da[l];
        }
      }
      lbarrier();
      if (r0 < rows) {
        const int okb = b < nb;
        const u32 bb = okb ? b : 0u;
        const u32 bi0 = ie_q8t_blk(r0, bb, nb);
        const G u32 *wp = w + (unsigned long)bi0 * 8ul;
        const vt_f16x4 s4 = *(const G vt_f16x4 *)(q + bi0);
        const u32x4 w00 = *(const G u32x4 *)(wp);
        const u32x4 w01 = *(const G u32x4 *)(wp + 4u);
        const u32x4 w10 = *(const G u32x4 *)(wp + 8u);
        const u32x4 w11 = *(const G u32x4 *)(wp + 12u);
        const u32x4 w20 = *(const G u32x4 *)(wp + 16u);
        const u32x4 w21 = *(const G u32x4 *)(wp + 20u);
        const u32x4 w30 = *(const G u32x4 *)(wp + 24u);
        const u32x4 w31 = *(const G u32x4 *)(wp + 28u);
        const float sw0 = (float)s4.x, sw1 = (float)s4.y, sw2 = (float)s4.z, sw3 = (float)s4.w;
#pragma clang loop unroll(disable)
        for (u32 m = 0u; m < nj; m++) {
          const u32x4 a0 = vtd16_a0[m][bb], a1 = vtd16_a1[m][bb];
          const float da = vtd16_da[m][bb];
          u32 d0 = ie_dot4_ss(0u, w00.x, a0.x), d1 = ie_dot4_ss(0u, w10.x, a0.x);
          u32 d2 = ie_dot4_ss(0u, w20.x, a0.x), d3 = ie_dot4_ss(0u, w30.x, a0.x);
          d0 = ie_dot4_ss(d0, w00.y, a0.y); d1 = ie_dot4_ss(d1, w10.y, a0.y);
          d2 = ie_dot4_ss(d2, w20.y, a0.y); d3 = ie_dot4_ss(d3, w30.y, a0.y);
          d0 = ie_dot4_ss(d0, w00.z, a0.z); d1 = ie_dot4_ss(d1, w10.z, a0.z);
          d2 = ie_dot4_ss(d2, w20.z, a0.z); d3 = ie_dot4_ss(d3, w30.z, a0.z);
          d0 = ie_dot4_ss(d0, w00.w, a0.w); d1 = ie_dot4_ss(d1, w10.w, a0.w);
          d2 = ie_dot4_ss(d2, w20.w, a0.w); d3 = ie_dot4_ss(d3, w30.w, a0.w);
          d0 = ie_dot4_ss(d0, w01.x, a1.x); d1 = ie_dot4_ss(d1, w11.x, a1.x);
          d2 = ie_dot4_ss(d2, w21.x, a1.x); d3 = ie_dot4_ss(d3, w31.x, a1.x);
          d0 = ie_dot4_ss(d0, w01.y, a1.y); d1 = ie_dot4_ss(d1, w11.y, a1.y);
          d2 = ie_dot4_ss(d2, w21.y, a1.y); d3 = ie_dot4_ss(d3, w31.y, a1.y);
          d0 = ie_dot4_ss(d0, w01.z, a1.z); d1 = ie_dot4_ss(d1, w11.z, a1.z);
          d2 = ie_dot4_ss(d2, w21.z, a1.z); d3 = ie_dot4_ss(d3, w31.z, a1.z);
          d0 = ie_dot4_ss(d0, w01.w, a1.w); d1 = ie_dot4_ss(d1, w11.w, a1.w);
          d2 = ie_dot4_ss(d2, w21.w, a1.w); d3 = ie_dot4_ss(d3, w31.w, a1.w);
          const float s0 = half_tree_f(okb ? (sw0 * da) * (float)(int)d0 : 0.0f);
          const float s1 = half_tree_f(okb ? (sw1 * da) * (float)(int)d1 : 0.0f);
          const float s2 = half_tree_f(okb ? (sw2 * da) * (float)(int)d2 : 0.0f);
          const float s3 = half_tree_f(okb ? (sw3 * da) * (float)(int)d3 : 0.0f);
          if (b == 0u) {
            G float *yo = (G float *)(Y + (unsigned long)list[pb + m] * ys) + r0;
            *(G f32x4 *)yo = (f32x4){s0, s1, s2, s3};
          }
        }
      }
    }
  }
  if (!moe_arrive(cnt + g, n_act)) return;
  {
    const u32 tok = t0 >> 4, q4 = t0 & 15u, j4 = rb + (q4 << 2u);
    if (tok < T && j4 < rows) {
      const G float *yt = (const G float *)(Y + (unsigned long)tok * y_tok_s);
      G float *ot = (G float *)((G u8 *)out + (unsigned long)tok * os);
      const G u32 *rt = (const G u32 *)((const G u8 *)route + (unsigned long)tok * rts);
      const G float *wt = (const G float *)(rt + K);
      float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
      for (u32 k = 0u; k < K; k++) {
        const float wk = wt[k];
        const f32x4 yf = *(const G f32x4 *)(yt + (unsigned long)k * rows + j4);
        a0 = __builtin_fmaf(wk, yf.x, a0);
        a1 = __builtin_fmaf(wk, yf.y, a1);
        a2 = __builtin_fmaf(wk, yf.z, a2);
        a3 = __builtin_fmaf(wk, yf.w, a3);
      }
      f32x4 out4 = (f32x4){a0, a1, a2, a3};
      if (res) {
        const f32x4 rv = *(const G f32x4 *)((const G u8 *)res + (unsigned long)tok * rs + (unsigned long)j4 * 4ul);
        if (sg_vec) {
          out4 += rv * sg_vec[tok];
        } else {
          out4 += rv;
        }
      }
      *(G f32x4 *)(ot + j4) = out4;
    }
  }
}


#include "ie_gemm_x8.inc" /* gfx11: MAT_Q8 prompt-chunk GEMM by groups with native WMMA */
/* ie_gemm_q8w64: ie_gemm_q8w with passes of 64 tokens, for chunks of up to 64 tokens: one pass reads the weights once
 * (33 tokens: 29% faster; at 4096 tokens 6.5% slower than 32-token passes) */
#pragma push_macro("X8_TT")
#undef X8_TT
#define X8_TT 4u
#define X8_SFX
#include "ie_gemm_x8.inc"
#undef X8_SFX
#pragma pop_macro("X8_TT")

/* The pairs of a prompt chunk by expert: pair p = t K + k (token t, choice
 * k) with expert route_t[k] (route_t = route + t rst bytes). offs[e] .. offs[e
 * + 1]: the list entries of expert e, in pair order (one workgroup: the
 * counts in LDS, then thread 0 places the pairs in order from LDS). */
#define MS_MAXP 32768u /* pairs per chunk (src/hip.c checks) */
#define MS_BMW 8192u /* words of token bitmaps per workgroup: its experts x ((T + 31) / 32) (Qwen4 4096: 32 x 128) */
static LDS u32 ms_cnt[1024];
static LDS u32 ms_bm[MS_BMW];
static LDS u32 ms_dup, ms_wt[NT / 32u];
/* a's exclusive prefix over the 32 lanes of a wave (*tot: the wave's sum) */
static inline u32 ms_wave_pre(u32 a, u32 l, u32 *tot) {
  u32 pre = 0u, s = 0u;
#pragma unroll
  for (u32 q = 0; q < 32u; q++) {
    const u32 v = (u32)__builtin_amdgcn_readlane((int)a, (int)q);
    pre += q < l ? v : 0u, s += v;
  }
  *tot = s;
  return pre;
}
/* The pairs (token, choice) grouped by expert, each expert's pairs in ascending order (a stable counting sort). Every
 * workgroup counts all the pairs' experts (LDS atomics) and takes the exclusive prefix over the experts (workgroup 0
 * writes offs); workgroup g owns the experts g epg .. (epg = n_exp / ngroups, rounded up): bit t of an owned expert's
 * bitmap says token t chose it, and a wave per expert reads the bitmap in token order (lane: one word; offsets from a
 * wave prefix of the popcounts; the choice index from the token's route row). A token chooses an expert at most once
 * (top-K), so token order is pair order. If a token chose an owned expert twice, or the bitmaps do not fit, thread 0
 * of the workgroup places that workgroup's experts' pairs one by one. */
KERNEL ie_moe_sort(const G u32 *route, u32 rst, u32 T, u32 K, u32 n_exp, G u32 *offs, G u32 *list) {
  const u32 t = tid(), l = lane(), w = t >> 5, np = T * K, nw = (T + 31u) >> 5, g = wgid(), ng = ngroups_x();
  const u32 epg = (n_exp + ng - 1u) / ng, e0 = g * epg < n_exp ? g * epg : n_exp, ne = n_exp - e0 < epg ? n_exp - e0 : epg;
  const int bm = epg * nw <= MS_BMW;
#define MS_E(p) (((const G u32 *)((const G u8 *)route + (unsigned long)((p) / K) * rst))[(p) % K])
  for (u32 e = t; e < n_exp; e += NT) ms_cnt[e] = 0u;
  if (bm)
    for (u32 i = t; i < ne * nw; i += NT) ms_bm[i] = 0u;
  if (t == 0u) ms_dup = 0u;
  barrier();
  for (u32 p = t; p < np; p += NT) {
    const u32 tk = p / K, e = MS_E(p);
    __atomic_fetch_add(&ms_cnt[e], 1u, __ATOMIC_RELAXED);
    if (bm && e - e0 < ne) {
      const u32 m = 1u << (tk & 31u);
      if (__atomic_fetch_or(&ms_bm[(e - e0) * nw + (tk >> 5)], m, __ATOMIC_RELAXED) & m) ms_dup = 1u;
    }
  }
  barrier();
  u32 carry = 0u;
  for (u32 c0 = 0; c0 < n_exp; c0 += NT) { /* the starts: ms_cnt[e] = counts of experts 0 .. e - 1 */
    const u32 e = c0 + t, v = e < n_exp ? ms_cnt[e] : 0u;
    u32 tot;
    const u32 pre = ms_wave_pre(v, l, &tot);
    if (l == 0u) ms_wt[w] = tot;
    barrier();
    u32 add = carry, all = 0u;
    for (u32 q = 0; q < NT / 32u; q++) add += q < w ? ms_wt[q] : 0u, all += ms_wt[q];
    if (e < n_exp) {
      ms_cnt[e] = add + pre;
      if (g == 0u) offs[e] = add + pre;
    }
    carry += all;
    barrier();
  }
  if (t == 0u && g == 0u) offs[n_exp] = carry;
  if (!bm || ms_dup) {
    if (t == 0u)
      for (u32 p = 0; p < np; p++) {
        const u32 e = MS_E(p);
        if (e - e0 < ne) list[ms_cnt[e]++] = p;
      }
    return;
  }
  for (u32 i = w; i < ne; i += NT / 32u) {
    const u32 e = e0 + i;
    u32 base = ms_cnt[e];
    for (u32 c = 0; c < nw; c += 32u) {
      const u32 wi = c + l, wd = wi < nw ? ms_bm[i * nw + wi] : 0u;
      u32 tot;
      u32 d = base + ms_wave_pre((u32)__builtin_popcount(wd), l, &tot);
      for (u32 m = wd; m; m &= m - 1u) {
        const u32 tk = 32u * wi + (u32)__builtin_ctz(m);
        const G u32 *rr = (const G u32 *)((const G u8 *)route + (unsigned long)tk * rst);
        u32 k = 0u;
        if (K == 8u) { /* the token's 8 choices in two reads */
          const u32x4 a = *(const G u32x4 *)rr, b = *(const G u32x4 *)(rr + 4);
          const u32 c8[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
#pragma unroll
          for (u32 q = 1; q < 8u; q++) k = c8[q] == e ? q : k;
        } else {
          while (rr[k] != e) k++;
        }
        list[d++] = tk * K + k;
      }
      base += tot;
    }
  }
#undef MS_E
}

/* Routing (wave 0 alone, no LDS, few registers: the megakernel; n <= 1024
 * experts, K <= 16 <= 32): s = sigmoid(logit); the K largest s + bias, one
 * at a time (ties: the smaller index); out = [K ids | K weights], weight k =
 * s_k / (sum of the K s + 1e-20) * scale, the sum in the order of the choice
 * (as moe_route in cpu.c). Lane l owns the experts l + 32 j (bit j of its
 * used mask); each round computes their sigmoids again; lane k keeps choice k. */
static inline u32 wave_min_u(u32 v) {
  u32 t;
  t = (u32)__builtin_amdgcn_update_dpp((int)v, (int)v, 0x108, 0xF, 0xF, false), v = t < v ? t : v;
  t = (u32)__builtin_amdgcn_update_dpp((int)v, (int)v, 0x104, 0xF, 0xF, false), v = t < v ? t : v;
  t = (u32)__builtin_amdgcn_update_dpp((int)v, (int)v, 0x102, 0xF, 0xF, false), v = t < v ? t : v;
  t = (u32)__builtin_amdgcn_update_dpp((int)v, (int)v, 0x101, 0xF, 0xF, false), v = t < v ? t : v;
  const u32 a = (u32)__builtin_amdgcn_readlane((int)v, 0), b = (u32)__builtin_amdgcn_readlane((int)v, 16);
  return a < b ? a : b;
}
/* ie_moe_route for n <= 256: lane l keeps the sigmoids (and choice values) of
 * its 8 experts l + 32 j; per round the largest choice value (wave_max_any),
 * then the smallest index that has it (wave_min_u): the same choice and the
 * same sum order as the general form. */
static inline void moe_route8(const G float *lg, u32 n, u32 K, const G float *bias, float scale, G u32 *out) {
  const u32 l = lane();
  const int sm = scale < 0.0f;
  const float ascale = sm ? -scale : scale;
  float sg[8], c[8];
  if (sm) {
    float mx = -__builtin_inff();
    for (u32 j = 0; j < 8u; j++) {
      const u32 i = l + 32u * j;
      if (i < n) mx = __builtin_fmaxf(mx, lg[i]);
    }
    const float M = wave_max_any(mx);
    float zs = 0.0f;
    for (u32 j = 0; j < 8u; j++) {
      const u32 i = l + 32u * j;
      sg[j] = i < n ? __builtin_expf(lg[i] - M) : 0.0f;
      zs += sg[j];
    }
    const float iz = 1.0f / wave_sum_all(zs);
    for (u32 j = 0; j < 8u; j++) {
      const u32 i = l + 32u * j;
      sg[j] *= iz;
      c[j] = i < n ? (bias ? sg[j] + bias[i] : sg[j]) : -__builtin_inff();
    }
  } else {
    for (u32 j = 0; j < 8u; j++) {
      const u32 i = l + 32u * j;
      sg[j] = i < n ? 1.0f / (1.0f + __builtin_expf(-lg[i])) : 0.0f;
      c[j] = i < n ? (bias ? sg[j] + bias[i] : sg[j]) : -__builtin_inff();
    }
  }
  u32 myid = 0u;
  float myw = 0.0f, sum = 0.0f;
  for (u32 k = 0; k < K; k++) {
    float bv = -__builtin_inff();
    for (u32 j = 0; j < 8u; j++) bv = __builtin_fmaxf(bv, c[j]);
    const float M = wave_max_any(bv);
    u32 bi = 0xFFFFFFFFu;
    for (u32 j = 8u; j-- > 0u;) /* the smallest index of this lane with the maximum */
      if (c[j] == M) bi = l + 32u * j;
    bi = wave_min_u(bi);
    const u32 own = bi & 31u, jj = bi >> 5;
    float sb = 0.0f;
    for (u32 j = 0; j < 8u; j++)
      if (j == jj) {
        sb = sg[j];
        if (l == own) c[j] = -__builtin_inff();
      }
    sb = I2F(__builtin_amdgcn_readlane(F2I(sb), __builtin_amdgcn_readfirstlane(own)));
    if (l == k) myid = bi, myw = sb;
    sum += sb;
  }
  const float inv = 1.0f / (sum + 1e-20f);
  if (l < K) out[l] = myid, ((G float *)out)[K + l] = myw * inv * ascale;
}
/* Qwen4 decode fused router GEMV (f32) + MoE top-K routing (bitwise ie_gemv_f32 + ie_moe_route).
 * Grid-stride over rows (tunable IE_RT_WG), x preloaded in registers for cols == 2048,
 * nontemporal weight loads (keeps MALL warm for ie_pf_run), last arriving WG runs moe_route8. */
KERNEL ie_q4_router_route(const G float *w, const G float *x, G float *y, u32 rows, u32 cols,
                          const G float *bias, const G float *res, u32 K, const G float *rbias,
                          float scale, G u32 *route, G u32 *cnt, G unsigned long *pfc) {
  if (pfc && wgid() == 0u && tid() == 0u) __atomic_store_n(pfc, (unsigned long)w, __ATOMIC_RELAXED);
  const u32 t0 = tid(), gstep = ngroups_x();
  if (cols == 2048u) {
    float xv[8];
#pragma unroll
    for (u32 k = 0; k < 8u; k++) xv[k] = x[t0 + k * NT];
    for (u32 r = wgid(); r < rows; r += gstep) {
      const G float *row = w + (unsigned long)r * 2048u;
      float wv[8];
#pragma unroll
      for (u32 k = 0; k < 8u; k++) wv[k] = __builtin_nontemporal_load(&row[t0 + k * NT]);
      float acc = 0.0f;
#pragma unroll
      for (u32 k = 0; k < 8u; k++) acc += wv[k] * xv[k];
      acc = wg_sum(acc);
      if (t0 == 0u) y[r] = epilogue(acc, r, bias, res);
    }
  } else {
    for (u32 r = wgid(); r < rows; r += gstep) {
      const float acc = gemv_f32_row(w + (unsigned long)r * cols, x, cols);
      if (t0 == 0u) y[r] = epilogue(acc, r, bias, res);
    }
  }
  if (!moe_arrive(cnt, gstep)) return;
  if (t0 < 32u) moe_route8(y, rows, K, rbias, scale, route);
}

/* decode-mk: Fused T=2..8 router f32 GEMV + moe_route8 + ie_moe_sort (ie_q4_router_route_xt8).
 * Reads 256x2048 router weights ONCE across all T <= 8 tokens (8x DRAM cut: 671 -> 84 MB), runs
 * moe_route8 across T waves in parallel in the last WG, and builds bitwise-exact ms_offs & ms_list.
 * Eliminates ie_gemv_f32_t + ie_moe_route + ie_moe_sort (3 launches -> 1 launch!). */
typedef float rt8_f4 __attribute__((ext_vector_type(4)));
static LDS rt8_f4 rt8_x[8][64]; /* 8,192 B: [t][c4], 256 floats/chunk x 8 tokens */
static LDS u32 rt8_ids[64];
static LDS u32 rt8_cnt[256];
static LDS u32 rt8_off[256];
static LDS u32 rt8_wsum[8];

KERNEL ie_q4_router_route_xt8(const G float *w, const G u8 *x, G u8 *y, u32 rows, u32 cols,
                              const G float *bias, const G u8 *res, u32 xs, u32 ys, u32 rs,
                              u32 T, u32 K, const G float *rbias, float scale, G u8 *route, u32 ost,
                              G u32 *ms_offs, G u32 *ms_list, G u32 *cnt, G u32 *ms_packs, G u32 *ms_npacks) {
  const u32 t0 = tid(), wv = t0 >> 5, l = lane(), gstep = ngroups_x();
  const u32 wstep = gstep * 8u, cols4 = cols >> 2;
  for (u32 rbase = wgid() * 8u; rbase < rows; rbase += wstep) {
    const u32 r = rbase + wv;
    const int has_r = r < rows;
    const G rt8_f4 *row = has_r ? (const G rt8_f4 *)(w + (unsigned long)r * cols) : (const G rt8_f4 *)w;
    rt8_f4 acc[8];
#pragma unroll
    for (u32 t = 0u; t < 8u; t++) acc[t] = (rt8_f4)(0.0f);
    for (u32 c4 = 0u; c4 < cols4; c4 += 64u) {
      if (c4 > 0u) lbarrier();
      if (wv < T) {
        const G rt8_f4 *xt4 = (const G rt8_f4 *)(x + (unsigned long)wv * xs) + c4;
        rt8_x[wv][l] = xt4[l];
        rt8_x[wv][l + 32u] = xt4[l + 32u];
      }
      lbarrier();
      if (has_r) {
        const rt8_f4 w0 = __builtin_nontemporal_load(&row[c4 + l]);
        const rt8_f4 w1 = __builtin_nontemporal_load(&row[c4 + l + 32u]);
#pragma unroll
        for (u32 t = 0u; t < 8u; t++) {
          if (t >= T) break;
          acc[t] += w0 * rt8_x[t][l] + w1 * rt8_x[t][l + 32u];
        }
      }
    }
    if (has_r) {
#pragma unroll
      for (u32 t = 0u; t < 8u; t++) {
        if (t >= T) break;
        const float a = wave_tree_f((acc[t][0] + acc[t][1]) + (acc[t][2] + acc[t][3]));
        if (l == 0u) {
          const G float *rr = res ? (const G float *)(res + (unsigned long)t * rs) : 0;
          ((G float *)(y + (unsigned long)t * ys))[r] = epilogue(a, r, bias, rr);
        }
      }
    }
    if (rbase + wstep < rows) lbarrier();
  }
  if (!moe_arrive(cnt, gstep)) return;
  if (wv < T) {
    moe_route8((const G float *)(y + (unsigned long)wv * ys), rows, K, rbias, scale,
               (G u32 *)(route + (unsigned long)wv * ost));
  }
  lbarrier();
  const u32 N = T * K;
  if (t0 < N) {
    const u32 tok = t0 / K, slot = t0 - tok * K;
    rt8_ids[t0] = ((const G u32 *)(route + (unsigned long)tok * ost))[slot];
  }
  lbarrier();
  u32 c = 0u;
  if (t0 < rows) {
    for (u32 p = 0u; p < N; p++) c += (rt8_ids[p] == t0);
  }
  rt8_cnt[t0] = c;
  lbarrier();
  if (l == 0u) {
    u32 s = 0u;
    for (u32 i = 0u; i < 32u; i++) s += rt8_cnt[wv * 32u + i];
    rt8_wsum[wv] = s;
  }
  lbarrier();
  if (t0 == 0u) {
    u32 run = 0u;
    for (u32 w_i = 0u; w_i < 8u; w_i++) {
      const u32 v = rt8_wsum[w_i];
      rt8_wsum[w_i] = run;
      run += v;
    }
  }
  lbarrier();
  if (l == 0u) {
    u32 run = rt8_wsum[wv];
    for (u32 i = 0u; i < 32u; i++) {
      rt8_off[wv * 32u + i] = run;
      run += rt8_cnt[wv * 32u + i];
    }
  }
  lbarrier();
  if (t0 < rows) {
    u32 pos = rt8_off[t0];
    ms_offs[t0] = pos;
    if (c > 0u) {
      for (u32 p = 0u; p < N; p++) {
        if (rt8_ids[p] == t0) ms_list[pos++] = p;
      }
    }
  }
  if (t0 == 0u) {
    ms_offs[rows] = N;
    if (ms_packs && ms_npacks) {
      u32 n0 = 0u, n1 = 0u, n2 = 0u;
      for (u32 e = 0u; e < rows; e++) {
        const u32 ce = rt8_cnt[e];
        if (ce >= 4u) n0++;
        else if (ce >= 2u) n1++;
        else if (ce == 1u) n2++;
      }
      u32 p0 = 0u, p1 = n0, p2 = n0 + n1;
      for (u32 e = 0u; e < rows; e++) {
        const u32 ce = rt8_cnt[e];
        if (ce >= 4u) ms_packs[p0++] = e;
        else if (ce >= 2u) ms_packs[p1++] = e;
        else if (ce == 1u) ms_packs[p2++] = e;
      }
      ms_npacks[0] = n0 + n1 + n2;
    }
  }
}


/* decode-mk: High-MLP 8x-b128 NT fused T=2..8 router GEMV + moe_route + moe_sort (IE_ROUTER_XT8=2).
 * 256 float4s/chunk (32 KB LDS) -> ONLY 2 chunks & 3 lbarrier()s for cols=2048 (vs 8 chunks & 15 barriers in v1!),
 * overlapping 8 x global_load_b128 slc dlc with rt8_x2 staging. 83v/16w (vs v1 109v/12w)! */
static LDS rt8_f4 rt8_x2[8][256]; /* 32,768 B */

KERNEL ie_q4_router_route_xt8_v2(const G float *w, const G u8 *x, G u8 *y, u32 rows, u32 cols,
                                 const G float *bias, const G u8 *res, u32 xs, u32 ys, u32 rs,
                                 u32 T, u32 K, const G float *rbias, float scale, G u8 *route, u32 ost,
                                 G u32 *ms_offs, G u32 *ms_list, G u32 *cnt, G u32 *ms_packs, G u32 *ms_npacks) {
  const u32 t0 = tid(), wv = t0 >> 5, l = lane(), gstep = ngroups_x();
  const u32 wstep = gstep * 8u, cols4 = cols >> 2;
  for (u32 rbase = wgid() * 8u; rbase < rows; rbase += wstep) {
    const u32 r = rbase + wv;
    const int has_r = r < rows;
    const G rt8_f4 *row = has_r ? (const G rt8_f4 *)(w + (unsigned long)r * cols) : (const G rt8_f4 *)w;
    float acc[8];
#pragma unroll
    for (u32 t = 0u; t < 8u; t++) acc[t] = 0.0f;
    for (u32 c4 = 0u; c4 < cols4; c4 += 256u) {
      if (c4 > 0u) lbarrier();
      if (wv < T) {
        const G rt8_f4 *xt4 = (const G rt8_f4 *)(x + (unsigned long)wv * xs) + c4;
        rt8_x2[wv][l]        = xt4[l];
        rt8_x2[wv][l + 32u]  = xt4[l + 32u];
        rt8_x2[wv][l + 64u]  = xt4[l + 64u];
        rt8_x2[wv][l + 96u]  = xt4[l + 96u];
        __builtin_amdgcn_sched_barrier(0);
        rt8_x2[wv][l + 128u] = xt4[l + 128u];
        rt8_x2[wv][l + 160u] = xt4[l + 160u];
        rt8_x2[wv][l + 192u] = xt4[l + 192u];
        rt8_x2[wv][l + 224u] = xt4[l + 224u];
      }
      __builtin_amdgcn_sched_barrier(0);
      /* Issue ALL 8 x b128 NT weight loads BEFORE lbarrier() so DRAM hides rt8_x2 staging + sync! */
      const rt8_f4 w0 = __builtin_nontemporal_load(&row[c4 + l]);
      const rt8_f4 w1 = __builtin_nontemporal_load(&row[c4 + l + 32u]);
      const rt8_f4 w2 = __builtin_nontemporal_load(&row[c4 + l + 64u]);
      const rt8_f4 w3 = __builtin_nontemporal_load(&row[c4 + l + 96u]);
      const rt8_f4 w4 = __builtin_nontemporal_load(&row[c4 + l + 128u]);
      const rt8_f4 w5 = __builtin_nontemporal_load(&row[c4 + l + 160u]);
      const rt8_f4 w6 = __builtin_nontemporal_load(&row[c4 + l + 192u]);
      const rt8_f4 w7 = __builtin_nontemporal_load(&row[c4 + l + 224u]);
      lbarrier();
      if (has_r) {
#pragma unroll
        for (u32 t = 0u; t < 8u; t++) {
          float s = acc[t];
          { const rt8_f4 a = rt8_x2[t][l], b = rt8_x2[t][l + 32u];
            s += (w0[0] * a[0] + w0[1] * a[1]) + (w0[2] * a[2] + w0[3] * a[3]);
            s += (w1[0] * b[0] + w1[1] * b[1]) + (w1[2] * b[2] + w1[3] * b[3]); }
          { const rt8_f4 a = rt8_x2[t][l + 64u], b = rt8_x2[t][l + 96u];
            s += (w2[0] * a[0] + w2[1] * a[1]) + (w2[2] * a[2] + w2[3] * a[3]);
            s += (w3[0] * b[0] + w3[1] * b[1]) + (w3[2] * b[2] + w3[3] * b[3]); }
          { const rt8_f4 a = rt8_x2[t][l + 128u], b = rt8_x2[t][l + 160u];
            s += (w4[0] * a[0] + w4[1] * a[1]) + (w4[2] * a[2] + w4[3] * a[3]);
            s += (w5[0] * b[0] + w5[1] * b[1]) + (w5[2] * b[2] + w5[3] * b[3]); }
          { const rt8_f4 a = rt8_x2[t][l + 192u], b = rt8_x2[t][l + 224u];
            s += (w6[0] * a[0] + w6[1] * a[1]) + (w6[2] * a[2] + w6[3] * a[3]);
            s += (w7[0] * b[0] + w7[1] * b[1]) + (w7[2] * b[2] + w7[3] * b[3]); }
          acc[t] = s;
          __builtin_amdgcn_sched_barrier(0);
        }
      }
    }
    if (has_r) {
#pragma unroll
      for (u32 t = 0u; t < 8u; t++) {
        if (t >= T) break;
        const float a = wave_tree_f(acc[t]);
        if (l == 0u) {
          const G float *rr = res ? (const G float *)(res + (unsigned long)t * rs) : 0;
          ((G float *)(y + (unsigned long)t * ys))[r] = epilogue(a, r, bias, rr);
        }
      }
    }
    if (rbase + wstep < rows) lbarrier();
  }
  if (!moe_arrive(cnt, gstep)) return;
  if (wv < T) {
    moe_route8((const G float *)(y + (unsigned long)wv * ys), rows, K, rbias, scale,
               (G u32 *)(route + (unsigned long)wv * ost));
  }
  lbarrier();
  const u32 N = T * K;
  if (t0 < N) {
    const u32 tok = t0 / K, slot = t0 - tok * K;
    rt8_ids[t0] = ((const G u32 *)(route + (unsigned long)tok * ost))[slot];
  }
  lbarrier();
  u32 c = 0u;
  if (t0 < rows) {
    for (u32 p = 0u; p < N; p++) c += (rt8_ids[p] == t0);
  }
  rt8_cnt[t0] = c;
  lbarrier();
  if (l == 0u) {
    u32 s = 0u;
    for (u32 i = 0u; i < 32u; i++) s += rt8_cnt[wv * 32u + i];
    rt8_wsum[wv] = s;
  }
  lbarrier();
  if (t0 == 0u) {
    u32 run = 0u;
    for (u32 w_i = 0u; w_i < 8u; w_i++) {
      const u32 v = rt8_wsum[w_i];
      rt8_wsum[w_i] = run;
      run += v;
    }
  }
  lbarrier();
  if (l == 0u) {
    u32 run = rt8_wsum[wv];
    for (u32 i = 0u; i < 32u; i++) {
      rt8_off[wv * 32u + i] = run;
      run += rt8_cnt[wv * 32u + i];
    }
  }
  lbarrier();
  if (t0 < rows) {
    u32 pos = rt8_off[t0];
    ms_offs[t0] = pos;
    if (c > 0u) {
      for (u32 p = 0u; p < N; p++) {
        if (rt8_ids[p] == t0) ms_list[pos++] = p;
      }
    }
  }
  if (t0 == 0u) {
    ms_offs[rows] = N;
    if (ms_packs && ms_npacks) {
      u32 n0 = 0u, n1 = 0u, n2 = 0u;
      for (u32 e = 0u; e < rows; e++) {
        const u32 ce = rt8_cnt[e];
        if (ce >= 4u) n0++;
        else if (ce >= 2u) n1++;
        else if (ce == 1u) n2++;
      }
      u32 p0 = 0u, p1 = n0, p2 = n0 + n1;
      for (u32 e = 0u; e < rows; e++) {
        const u32 ce = rt8_cnt[e];
        if (ce >= 4u) ms_packs[p0++] = e;
        else if (ce >= 2u) ms_packs[p1++] = e;
        else if (ce == 1u) ms_packs[p2++] = e;
      }
      ms_npacks[0] = n0 + n1 + n2;
    }
  }
}


/* decode-mk: Split-K 2-row/wave 8x-GX_WLD Q8 GEMV for T=2..8, 64 < nb <= 512 (IE_XT8_SK=1/2).
 * Grid (ng_row=(rows+15)/16, ks=(nb+63)/64): for hc_down (rows=260, nb=256) launches 17 x 4 = 68 WGs
 * (6.8 waves/SIMD across all 20 WGPs in 1 concurrent pass vs 17 WGs / 1.7 waves/SIMD in xt8_k2!).
 * 18,432 B LDS loaded ONCE, 1 lbarrier, 8 x GX_WLD overlapped with LDS staging, deterministic moe_arrive reduce. */

/* decode-mk: T=9..16 High-MLP 4x-b128 NT fused router GEMV + moe_route + moe_sort (IE_ROUTER_XT8 >= 1).
 * 32 KB rt16_x2[16][128] -> 4 chunks for cols=2048, 4x b128 NT overlapped with x staging, rt16_ids[128] for T*K<=128. */
static LDS rt8_f4 rt16_x2[16][128]; /* 32,768 B */
static LDS u32 rt16_ids[128];       /*    512 B */

KERNEL ie_q4_router_route_xt16_v2(const G float *w, const G u8 *x, G u8 *y, u32 rows, u32 cols,
                                  const G float *bias, const G u8 *res, u32 xs, u32 ys, u32 rs,
                                  u32 T, u32 K, const G float *rbias, float scale, G u8 *route, u32 ost,
                                  G u32 *ms_offs, G u32 *ms_list, G u32 *cnt, G u32 *ms_packs, G u32 *ms_npacks) {
  const u32 t0 = tid(), wv = t0 >> 5, l = lane(), gstep = ngroups_x();
  const u32 wstep = gstep * 8u, cols4 = cols >> 2;
  for (u32 rbase = wgid() * 8u; rbase < rows; rbase += wstep) {
    const u32 r = rbase + wv;
    const int has_r = r < rows;
    const G rt8_f4 *row = has_r ? (const G rt8_f4 *)(w + (unsigned long)r * cols) : (const G rt8_f4 *)w;
    float acc[16];
#pragma unroll
    for (u32 t = 0u; t < 16u; t++) acc[t] = 0.0f;
    for (u32 c4 = 0u; c4 < cols4; c4 += 128u) {
      if (c4 > 0u) lbarrier();
      for (u32 tok = wv; tok < T; tok += 8u) {
        const G rt8_f4 *xt4 = (const G rt8_f4 *)(x + (unsigned long)tok * xs) + c4;
        rt16_x2[tok][l]       = xt4[l];
        rt16_x2[tok][l + 32u] = xt4[l + 32u];
        rt16_x2[tok][l + 64u] = xt4[l + 64u];
        rt16_x2[tok][l + 96u] = xt4[l + 96u];
      }
      __builtin_amdgcn_sched_barrier(0);
      const rt8_f4 w0 = __builtin_nontemporal_load(&row[c4 + l]);
      const rt8_f4 w1 = __builtin_nontemporal_load(&row[c4 + l + 32u]);
      const rt8_f4 w2 = __builtin_nontemporal_load(&row[c4 + l + 64u]);
      const rt8_f4 w3 = __builtin_nontemporal_load(&row[c4 + l + 96u]);
      lbarrier();
      if (has_r) {
#pragma unroll
        for (u32 t = 0u; t < 16u; t++) {
          float s = acc[t];
          { const rt8_f4 a = rt16_x2[t][l], b = rt16_x2[t][l + 32u];
            s += (w0[0] * a[0] + w0[1] * a[1]) + (w0[2] * a[2] + w0[3] * a[3]);
            s += (w1[0] * b[0] + w1[1] * b[1]) + (w1[2] * b[2] + w1[3] * b[3]); }
          { const rt8_f4 a = rt16_x2[t][l + 64u], b = rt16_x2[t][l + 96u];
            s += (w2[0] * a[0] + w2[1] * a[1]) + (w2[2] * a[2] + w2[3] * a[3]);
            s += (w3[0] * b[0] + w3[1] * b[1]) + (w3[2] * b[2] + w3[3] * b[3]); }
          acc[t] = s;
          __builtin_amdgcn_sched_barrier(0);
        }
      }
    }
    if (has_r) {
#pragma unroll
      for (u32 t = 0u; t < 16u; t++) {
        if (t >= T) break;
        const float a = wave_tree_f(acc[t]);
        if (l == 0u) {
          const G float *rr = res ? (const G float *)(res + (unsigned long)t * rs) : 0;
          ((G float *)(y + (unsigned long)t * ys))[r] = epilogue(a, r, bias, rr);
        }
      }
    }
    if (rbase + wstep < rows) lbarrier();
  }
  if (!moe_arrive(cnt, gstep)) return;
  for (u32 tok = wv; tok < T; tok += 8u) {
    moe_route8((const G float *)(y + (unsigned long)tok * ys), rows, K, rbias, scale,
               (G u32 *)(route + (unsigned long)tok * ost));
  }
  lbarrier();
  const u32 N = T * K;
  if (t0 < N) {
    const u32 tok = t0 / K, slot = t0 - tok * K;
    rt16_ids[t0] = ((const G u32 *)(route + (unsigned long)tok * ost))[slot];
  }
  lbarrier();
  u32 c = 0u;
  if (t0 < rows) {
    for (u32 p = 0u; p < N; p++) c += (rt16_ids[p] == t0);
  }
  rt8_cnt[t0] = c;
  lbarrier();
  if (l == 0u) {
    u32 s = 0u;
    for (u32 i = 0u; i < 32u; i++) s += rt8_cnt[wv * 32u + i];
    rt8_wsum[wv] = s;
  }
  lbarrier();
  if (t0 == 0u) {
    u32 run = 0u;
    for (u32 w_i = 0u; w_i < 8u; w_i++) {
      const u32 v = rt8_wsum[w_i];
      rt8_wsum[w_i] = run;
      run += v;
    }
  }
  lbarrier();
  if (l == 0u) {
    u32 run = rt8_wsum[wv];
    for (u32 i = 0u; i < 32u; i++) {
      rt8_off[wv * 32u + i] = run;
      run += rt8_cnt[wv * 32u + i];
    }
  }
  lbarrier();
  if (t0 < rows) {
    u32 pos = rt8_off[t0];
    ms_offs[t0] = pos;
    if (c > 0u) {
      for (u32 p = 0u; p < N; p++) {
        if (rt16_ids[p] == t0) ms_list[pos++] = p;
      }
    }
  }
  if (t0 == 0u) {
    ms_offs[rows] = N;
    if (ms_packs && ms_npacks) {
      u32 n0 = 0u, n1 = 0u, n2 = 0u;
      for (u32 e = 0u; e < rows; e++) {
        const u32 ce = rt8_cnt[e];
        if (ce >= 4u) n0++;
        else if (ce >= 2u) n1++;
        else if (ce == 1u) n2++;
      }
      u32 p0 = 0u, p1 = n0, p2 = n0 + n1;
      for (u32 e = 0u; e < rows; e++) {
        const u32 ce = rt8_cnt[e];
        if (ce >= 4u) ms_packs[p0++] = e;
        else if (ce >= 2u) ms_packs[p1++] = e;
        else if (ce == 1u) ms_packs[p2++] = e;
      }
      ms_npacks[0] = n0 + n1 + n2;
    }
  }
}

/* decode-mk: T=9..16 Split-K 2-row/wave 8x-GX_WLD Q8 GEMV for 64 < nb <= 512, rows <= 512 (hc_down 260x8192).
 * Grid (ng_row=(rows+15)/16, ks=(nb+63)/64): 68 WGs, 8x GX_WLD before xq staging, 256-thread 1-pass final reduce! */

/* decode-mk: T=9..16 Grid-Stride Split-K=2 2-row/wave 8x-GX_WLD Q8 GEMV for 64 < nb <= 128 (wo 2048x4096).
 * Grid (gr <= 20, ks = 2) -> <= 40 WGs total: stages xq ONCE into 36,864 B LDS (ZERO lbarriers in row loop!),
 * full 8x GX_WLD burst (2x MLP of xt16_k64!), zero acc[16] array, deterministic moe_arrive(&cnt[rg], 2) reduce! */
KERNEL ie_gemv_q8q8_xt16_128sk2(const G u32 *qw, const G f16 *qs, const G u8 *xq, G float *y, u32 rows, u32 nb,
                                const G float *bias, const G float *res, u32 T, u32 xs, u32 ys, u32 rs,
                                G float *part, G u32 *cnt) {
#pragma clang fp contract(off)
  const u32 rg = wgid(), kidx = tokid(), t0 = tid(), wv = t0 >> 5, l = lane();
  const u32 b_base = kidx * 64u, wstep = ngroups_x() * 16u;
  for (u32 tok = wv; tok < T; tok += 8u) {
    const G u8 *xt = xq + (unsigned long)tok * xs;
    const G u32 *aw = (const G u32 *)xt;
    const G float *da = (const G float *)(xt + 32u * nb);
    const u32 i0 = b_base + l, i1 = b_base + 32u + l;
    if (i0 < nb) {
      xt16_a0[tok][l] = *(const G u32x4 *)(aw + i0 * 8u);
      xt16_a1[tok][l] = *(const G u32x4 *)(aw + i0 * 8u + 4u);
      xt16_da[tok][l] = da[i0];
    } else {
      xt16_da[tok][l] = 0.0f;
    }
    if (i1 < nb) {
      xt16_a0[tok][l + 32u] = *(const G u32x4 *)(aw + i1 * 8u);
      xt16_a1[tok][l + 32u] = *(const G u32x4 *)(aw + i1 * 8u + 4u);
      xt16_da[tok][l + 32u] = da[i1];
    } else {
      xt16_da[tok][l + 32u] = 0.0f;
    }
  }
  lbarrier();
  const int ok0 = b_base + l < nb, ok1 = b_base + 32u + l < nb;
  const u32 nb_0 = ok0 ? b_base + l : 0u, nb_1 = ok1 ? b_base + 32u + l : 0u;
  const unsigned long nb8 = (unsigned long)nb * 8ul;
  const unsigned long p_koff = (unsigned long)kidx * (unsigned long)T * (unsigned long)rows;
  const u32 r_init = (u32)__builtin_amdgcn_readfirstlane((int)((rg * 8u + wv) * 2u));
  for (u32 r0 = r_init; r0 < rows; r0 += wstep) {
    const u32 r1 = r0 + 1u;
    const int has1 = r1 < rows;
    const u32 rr1 = has1 ? r1 : r0;
    const G u32 *rwa = qw + (unsigned long)r0 * nb8, *rwb = qw + (unsigned long)rr1 * nb8;
    const G f16 *rsa = qs + (unsigned long)r0 * nb, *rsb = qs + (unsigned long)rr1 * nb;
    const u32x4 w00a = GX_WLD(rwa + nb_0 * 8u), w01a = GX_WLD(rwa + nb_0 * 8u + 4u);
    const u32x4 w10a = GX_WLD(rwa + nb_1 * 8u), w11a = GX_WLD(rwa + nb_1 * 8u + 4u);
    const u32x4 w00b = GX_WLD(rwb + nb_0 * 8u), w01b = GX_WLD(rwb + nb_0 * 8u + 4u);
    const u32x4 w10b = GX_WLD(rwb + nb_1 * 8u), w11b = GX_WLD(rwb + nb_1 * 8u + 4u);
    const f16 s0ha = rsa[nb_0], s1ha = rsa[nb_1], s0hb = rsb[nb_0], s1hb = rsb[nb_1];
    const float m0a = ok0 ? (float)s0ha : 0.0f, m1a = ok1 ? (float)s1ha : 0.0f;
    const float m0b = ok0 ? (float)s0hb : 0.0f, m1b = ok1 ? (float)s1hb : 0.0f;
#pragma clang loop unroll(disable)
    for (u32 t = 0u; t < T; t++) {
      const u32x4 a0 = xt16_a0[t][l], a1 = xt16_a1[t][l];
      const u32x4 b0v = xt16_a0[t][l + 32u], b1v = xt16_a1[t][l + 32u];
      const float d_0 = xt16_da[t][l], d_1 = xt16_da[t][l + 32u];
      u32 d0a = ie_dot4_ss(0u, w00a.x, a0.x), d0b = ie_dot4_ss(0u, w00b.x, a0.x);
      d0a = ie_dot4_ss(d0a, w00a.y, a0.y); d0b = ie_dot4_ss(d0b, w00b.y, a0.y);
      d0a = ie_dot4_ss(d0a, w00a.z, a0.z); d0b = ie_dot4_ss(d0b, w00b.z, a0.z);
      d0a = ie_dot4_ss(d0a, w00a.w, a0.w); d0b = ie_dot4_ss(d0b, w00b.w, a0.w);
      d0a = ie_dot4_ss(d0a, w01a.x, a1.x); d0b = ie_dot4_ss(d0b, w01b.x, a1.x);
      d0a = ie_dot4_ss(d0a, w01a.y, a1.y); d0b = ie_dot4_ss(d0b, w01b.y, a1.y);
      d0a = ie_dot4_ss(d0a, w01a.z, a1.z); d0b = ie_dot4_ss(d0b, w01b.z, a1.z);
      d0a = ie_dot4_ss(d0a, w01a.w, a1.w); d0b = ie_dot4_ss(d0b, w01b.w, a1.w);
      float va = 0.0f + (m0a * d_0) * (float)(int)d0a;
      float vb = 0.0f + (m0b * d_0) * (float)(int)d0b;
      u32 d1a = ie_dot4_ss(0u, w10a.x, b0v.x), d1b = ie_dot4_ss(0u, w10b.x, b0v.x);
      d1a = ie_dot4_ss(d1a, w10a.y, b0v.y); d1b = ie_dot4_ss(d1b, w10b.y, b0v.y);
      d1a = ie_dot4_ss(d1a, w10a.z, b0v.z); d1b = ie_dot4_ss(d1b, w10b.z, b0v.z);
      d1a = ie_dot4_ss(d1a, w10a.w, b0v.w); d1b = ie_dot4_ss(d1b, w10b.w, b0v.w);
      d1a = ie_dot4_ss(d1a, w11a.x, b1v.x); d1b = ie_dot4_ss(d1b, w11b.x, b1v.x);
      d1a = ie_dot4_ss(d1a, w11a.y, b1v.y); d1b = ie_dot4_ss(d1b, w11b.y, b1v.y);
      d1a = ie_dot4_ss(d1a, w11a.z, b1v.z); d1b = ie_dot4_ss(d1b, w11b.z, b1v.z);
      d1a = ie_dot4_ss(d1a, w11a.w, b1v.w); d1b = ie_dot4_ss(d1b, w11b.w, b1v.w);
      const float vt0 = wave_tree_f(va + (m1a * d_1) * (float)(int)d1a);
      const float vt1 = wave_tree_f(vb + (m1b * d_1) * (float)(int)d1b);
      if (l == 0u) {
        const unsigned long poff = p_koff + (unsigned long)t * rows;
        part[poff + r0] = vt0;
        if (has1) part[poff + r1] = vt1;
      }
    }
  }
  if (!moe_arrive(cnt + rg, 2u)) return;
  {
    const u32 t = t0 >> 4, rm = t0 & 15u;
    if (t < T) {
      const unsigned long tr_off = (unsigned long)t * rows;
      const unsigned long p1_off = (unsigned long)T * rows + tr_off;
      const unsigned long y_off = (unsigned long)t * ys;
      const unsigned long r_off = (unsigned long)t * rs;
      for (u32 rbase = rg * 16u; rbase < rows; rbase += wstep) {
        const u32 r = rbase + rm;
        if (r < rows) {
          float sum = part[tr_off + r] + part[p1_off + r];
          if (bias) sum += bias[r];
          if (res) sum += res[r_off + r];
          y[y_off + r] = sum;
        }
      }
    }
  }
}

KERNEL ie_gemv_q8q8_xt16_sk4(const G u32 *qw, const G f16 *qs, const G u8 *xq, G float *y, u32 rows, u32 nb,
                             const G float *bias, const G float *res, u32 T, u32 xs, u32 ys, u32 rs,
                             G float *part, G u32 *cnt, u32 ks) {
#pragma clang fp contract(off)
  const u32 rg = wgid(), kidx = tokid(), t0 = tid(), wv = t0 >> 5, l = lane();
  const u32 b_base = kidx * 64u;
  const u32 r0 = (u32)__builtin_amdgcn_readfirstlane((int)(rg * 16u + wv * 2u));
  const u32 r1 = r0 + 1u;
  const int has0 = r0 < rows, has1 = r1 < rows;
  const u32 rr0 = has0 ? r0 : 0u, rr1 = has1 ? r1 : rr0;
  const int ok0 = b_base + l < nb, ok1 = b_base + 32u + l < nb;
  const u32 nb_0 = ok0 ? b_base + l : 0u, nb_1 = ok1 ? b_base + 32u + l : 0u;
  const unsigned long nb8 = (unsigned long)nb * 8ul;
  const G u32 *rwa = qw + (unsigned long)rr0 * nb8, *rwb = qw + (unsigned long)rr1 * nb8;
  const G f16 *rsa = qs + (unsigned long)rr0 * nb, *rsb = qs + (unsigned long)rr1 * nb;
  /* Issue ALL 8 x GX_WLD + 4 f16 scales BEFORE xq LDS staging so DRAM overlaps L2 xq loads! */
  const u32x4 w00a = GX_WLD(rwa + nb_0 * 8u), w01a = GX_WLD(rwa + nb_0 * 8u + 4u);
  const u32x4 w10a = GX_WLD(rwa + nb_1 * 8u), w11a = GX_WLD(rwa + nb_1 * 8u + 4u);
  const u32x4 w00b = GX_WLD(rwb + nb_0 * 8u), w01b = GX_WLD(rwb + nb_0 * 8u + 4u);
  const u32x4 w10b = GX_WLD(rwb + nb_1 * 8u), w11b = GX_WLD(rwb + nb_1 * 8u + 4u);
  const f16 s0ha = rsa[nb_0], s1ha = rsa[nb_1], s0hb = rsb[nb_0], s1hb = rsb[nb_1];
  __builtin_amdgcn_sched_barrier(0);
  for (u32 tok = wv; tok < T; tok += 8u) {
    const G u8 *xt = xq + (unsigned long)tok * xs;
    const G u32 *aw = (const G u32 *)xt;
    const G float *da = (const G float *)(xt + 32u * nb);
    const u32 i0 = b_base + l, i1 = b_base + 32u + l;
    if (i0 < nb) {
      xt16_a0[tok][l] = *(const G u32x4 *)(aw + i0 * 8u);
      xt16_a1[tok][l] = *(const G u32x4 *)(aw + i0 * 8u + 4u);
      xt16_da[tok][l] = da[i0];
    } else {
      xt16_da[tok][l] = 0.0f;
    }
    if (i1 < nb) {
      xt16_a0[tok][l + 32u] = *(const G u32x4 *)(aw + i1 * 8u);
      xt16_a1[tok][l + 32u] = *(const G u32x4 *)(aw + i1 * 8u + 4u);
      xt16_da[tok][l + 32u] = da[i1];
    } else {
      xt16_da[tok][l + 32u] = 0.0f;
    }
  }
  lbarrier();
  if (has0) {
    const float m0a = ok0 ? (float)s0ha : 0.0f, m1a = ok1 ? (float)s1ha : 0.0f;
    const float m0b = ok0 ? (float)s0hb : 0.0f, m1b = ok1 ? (float)s1hb : 0.0f;
    const unsigned long pbase = ((unsigned long)rg * ks + kidx) * 256ul + (unsigned long)(wv * 2u);
#pragma clang loop unroll(disable)
    for (u32 t = 0u; t < T; t++) {
      const u32x4 a0 = xt16_a0[t][l], a1 = xt16_a1[t][l];
      const u32x4 b0v = xt16_a0[t][l + 32u], b1v = xt16_a1[t][l + 32u];
      const float d_0 = xt16_da[t][l], d_1 = xt16_da[t][l + 32u];
      u32 d0a = ie_dot4_ss(0u, w00a.x, a0.x), d0b = ie_dot4_ss(0u, w00b.x, a0.x);
      d0a = ie_dot4_ss(d0a, w00a.y, a0.y); d0b = ie_dot4_ss(d0b, w00b.y, a0.y);
      d0a = ie_dot4_ss(d0a, w00a.z, a0.z); d0b = ie_dot4_ss(d0b, w00b.z, a0.z);
      d0a = ie_dot4_ss(d0a, w00a.w, a0.w); d0b = ie_dot4_ss(d0b, w00b.w, a0.w);
      d0a = ie_dot4_ss(d0a, w01a.x, a1.x); d0b = ie_dot4_ss(d0b, w01b.x, a1.x);
      d0a = ie_dot4_ss(d0a, w01a.y, a1.y); d0b = ie_dot4_ss(d0b, w01b.y, a1.y);
      d0a = ie_dot4_ss(d0a, w01a.z, a1.z); d0b = ie_dot4_ss(d0b, w01b.z, a1.z);
      d0a = ie_dot4_ss(d0a, w01a.w, a1.w); d0b = ie_dot4_ss(d0b, w01b.w, a1.w);
      float va = 0.0f + (m0a * d_0) * (float)(int)d0a;
      float vb = 0.0f + (m0b * d_0) * (float)(int)d0b;
      u32 d1a = ie_dot4_ss(0u, w10a.x, b0v.x), d1b = ie_dot4_ss(0u, w10b.x, b0v.x);
      d1a = ie_dot4_ss(d1a, w10a.y, b0v.y); d1b = ie_dot4_ss(d1b, w10b.y, b0v.y);
      d1a = ie_dot4_ss(d1a, w10a.z, b0v.z); d1b = ie_dot4_ss(d1b, w10b.z, b0v.z);
      d1a = ie_dot4_ss(d1a, w10a.w, b0v.w); d1b = ie_dot4_ss(d1b, w10b.w, b0v.w);
      d1a = ie_dot4_ss(d1a, w11a.x, b1v.x); d1b = ie_dot4_ss(d1b, w11b.x, b1v.x);
      d1a = ie_dot4_ss(d1a, w11a.y, b1v.y); d1b = ie_dot4_ss(d1b, w11b.y, b1v.y);
      d1a = ie_dot4_ss(d1a, w11a.z, b1v.z); d1b = ie_dot4_ss(d1b, w11b.z, b1v.z);
      d1a = ie_dot4_ss(d1a, w11a.w, b1v.w); d1b = ie_dot4_ss(d1b, w11b.w, b1v.w);
      const float vt0 = wave_tree_f(va + (m1a * d_1) * (float)(int)d1a);
      const float vt1 = wave_tree_f(vb + (m1b * d_1) * (float)(int)d1b);
      if (l == 0u) {
        part[pbase + (unsigned long)t * 16ul] = vt0;
        if (has1) part[pbase + (unsigned long)t * 16ul + 1ul] = vt1;
      }
    }
  }
  if (!moe_arrive(cnt + rg, ks)) return;
  {
    const u32 t = t0 >> 4, rm = t0 & 15u, r = rg * 16u + rm;
    if (t < T && r < rows) {
      const unsigned long rbase = (unsigned long)rg * ks * 256ul + (unsigned long)t * 16ul + rm;
      float sum = 0.0f;
      for (u32 s = 0u; s < ks; s++) sum += part[rbase + (unsigned long)s * 256ul];
      if (bias) sum += bias[r];
      if (res) sum += res[(unsigned long)t * rs + r];
      y[(unsigned long)t * ys + r] = sum;
    }
  }
}

KERNEL ie_gemv_q8q8_xt8_sk4(const G u32 *qw, const G f16 *qs, const G u8 *xq, G float *y, u32 rows, u32 nb,
                            const G float *bias, const G float *res, u32 T, u32 xs, u32 ys, u32 rs,
                            G float *part, G u32 *cnt, u32 ks) {
#pragma clang fp contract(off)
  const u32 rg = wgid(), kidx = tokid(), t0 = tid(), wv = t0 >> 5, l = lane();
  const u32 b_base = kidx * 64u;
  if (wv < T) {
    const G u8 *xt = xq + (unsigned long)wv * xs;
    const G u32 *aw = (const G u32 *)xt;
    const G float *da = (const G float *)(xt + 32u * nb);
    const u32 i0 = b_base + l, i1 = b_base + 32u + l;
    if (i0 < nb) {
      xt8_a0[wv][l] = *(const G u32x4 *)(aw + i0 * 8u);
      xt8_a1[wv][l] = *(const G u32x4 *)(aw + i0 * 8u + 4u);
      xt8_da[wv][l] = da[i0];
    } else {
      xt8_da[wv][l] = 0.0f;
    }
    if (i1 < nb) {
      xt8_a0[wv][l + 32u] = *(const G u32x4 *)(aw + i1 * 8u);
      xt8_a1[wv][l + 32u] = *(const G u32x4 *)(aw + i1 * 8u + 4u);
      xt8_da[wv][l + 32u] = da[i1];
    } else {
      xt8_da[wv][l + 32u] = 0.0f;
    }
  }
  const u32 r0 = (u32)__builtin_amdgcn_readfirstlane((int)(rg * 16u + wv * 2u));
  const u32 r1 = r0 + 1u;
  const int has0 = r0 < rows, has1 = r1 < rows;
  const u32 rr0 = has0 ? r0 : 0u, rr1 = has1 ? r1 : rr0;
  const int ok0 = b_base + l < nb, ok1 = b_base + 32u + l < nb;
  const u32 nb_0 = ok0 ? b_base + l : 0u, nb_1 = ok1 ? b_base + 32u + l : 0u;
  const unsigned long nb8 = (unsigned long)nb * 8ul;
  const G u32 *rwa = qw + (unsigned long)rr0 * nb8, *rwb = qw + (unsigned long)rr1 * nb8;
  const G f16 *rsa = qs + (unsigned long)rr0 * nb, *rsb = qs + (unsigned long)rr1 * nb;
  /* Issue ALL 8 x GX_WLD + 4 f16 scales BEFORE lbarrier() so DRAM overlaps xq LDS staging! */
  const u32x4 w00a = GX_WLD(rwa + nb_0 * 8u), w01a = GX_WLD(rwa + nb_0 * 8u + 4u);
  const u32x4 w10a = GX_WLD(rwa + nb_1 * 8u), w11a = GX_WLD(rwa + nb_1 * 8u + 4u);
  const u32x4 w00b = GX_WLD(rwb + nb_0 * 8u), w01b = GX_WLD(rwb + nb_0 * 8u + 4u);
  const u32x4 w10b = GX_WLD(rwb + nb_1 * 8u), w11b = GX_WLD(rwb + nb_1 * 8u + 4u);
  const f16 s0ha = rsa[nb_0], s1ha = rsa[nb_1], s0hb = rsb[nb_0], s1hb = rsb[nb_1];
  lbarrier();
  const float m0a = ok0 ? (float)s0ha : 0.0f, m1a = ok1 ? (float)s1ha : 0.0f;
  const float m0b = ok0 ? (float)s0hb : 0.0f, m1b = ok1 ? (float)s1hb : 0.0f;
  const unsigned long pbase = ((unsigned long)rg * ks + kidx) * 128ul + (unsigned long)(wv * 2u);
#pragma unroll
  for (u32 t = 0u; t < 8u; t++) {
    if (t >= T) break;
    const u32x4 a0 = xt8_a0[t][l], a1 = xt8_a1[t][l];
    const u32x4 b0v = xt8_a0[t][l + 32u], b1v = xt8_a1[t][l + 32u];
    const float d_0 = xt8_da[t][l], d_1 = xt8_da[t][l + 32u];
    u32 d0a = ie_dot4_ss(0u, w00a.x, a0.x), d0b = ie_dot4_ss(0u, w00b.x, a0.x);
    d0a = ie_dot4_ss(d0a, w00a.y, a0.y); d0b = ie_dot4_ss(d0b, w00b.y, a0.y);
    d0a = ie_dot4_ss(d0a, w00a.z, a0.z); d0b = ie_dot4_ss(d0b, w00b.z, a0.z);
    d0a = ie_dot4_ss(d0a, w00a.w, a0.w); d0b = ie_dot4_ss(d0b, w00b.w, a0.w);
    d0a = ie_dot4_ss(d0a, w01a.x, a1.x); d0b = ie_dot4_ss(d0b, w01b.x, a1.x);
    d0a = ie_dot4_ss(d0a, w01a.y, a1.y); d0b = ie_dot4_ss(d0b, w01b.y, a1.y);
    d0a = ie_dot4_ss(d0a, w01a.z, a1.z); d0b = ie_dot4_ss(d0b, w01b.z, a1.z);
    d0a = ie_dot4_ss(d0a, w01a.w, a1.w); d0b = ie_dot4_ss(d0b, w01b.w, a1.w);
    float va = 0.0f + (m0a * d_0) * (float)(int)d0a;
    float vb = 0.0f + (m0b * d_0) * (float)(int)d0b;
    u32 d1a = ie_dot4_ss(0u, w10a.x, b0v.x), d1b = ie_dot4_ss(0u, w10b.x, b0v.x);
    d1a = ie_dot4_ss(d1a, w10a.y, b0v.y); d1b = ie_dot4_ss(d1b, w10b.y, b0v.y);
    d1a = ie_dot4_ss(d1a, w10a.z, b0v.z); d1b = ie_dot4_ss(d1b, w10b.z, b0v.z);
    d1a = ie_dot4_ss(d1a, w10a.w, b0v.w); d1b = ie_dot4_ss(d1b, w10b.w, b0v.w);
    d1a = ie_dot4_ss(d1a, w11a.x, b1v.x); d1b = ie_dot4_ss(d1b, w11b.x, b1v.x);
    d1a = ie_dot4_ss(d1a, w11a.y, b1v.y); d1b = ie_dot4_ss(d1b, w11b.y, b1v.y);
    d1a = ie_dot4_ss(d1a, w11a.z, b1v.z); d1b = ie_dot4_ss(d1b, w11b.z, b1v.z);
    d1a = ie_dot4_ss(d1a, w11a.w, b1v.w); d1b = ie_dot4_ss(d1b, w11b.w, b1v.w);
    const float vt0 = wave_tree_f(va + (m1a * d_1) * (float)(int)d1a);
    const float vt1 = wave_tree_f(vb + (m1b * d_1) * (float)(int)d1b);
    if (l == 0u && has0) {
      part[pbase + (unsigned long)t * 16ul] = vt0;
      if (has1) part[pbase + (unsigned long)t * 16ul + 1ul] = vt1;
    }
    __builtin_amdgcn_sched_barrier(0);
  }
  if (!moe_arrive(cnt + rg, ks)) return;
  if (t0 < 128u) {
    const u32 t = t0 >> 4, rm = t0 & 15u, r = rg * 16u + rm;
    if (t < T && r < rows) {
      const unsigned long rbase = (unsigned long)rg * ks * 128ul + (unsigned long)t * 16ul + rm;
      float sum = 0.0f;
      for (u32 s = 0u; s < ks; s++) sum += part[rbase + (unsigned long)s * 128ul];
      if (bias) sum += bias[r];
      if (res) sum += res[(unsigned long)t * rs + r];
      y[(unsigned long)t * ys + r] = sum;
    }
  }
}

KERNEL ie_moe_route(const G float *lg, u32 n, u32 K, const G float *bias, float scale, G u32 *out, u32 ls, u32 ost) {
  if (tid() >= 32u) return;
  lg = TOKC(lg, ls), out = TOK(out, ost); /* token tokid() (grid y) */
  if (n <= 256u) {
    moe_route8(lg, n, K, bias, scale, out);
    return;
  }
  const u32 l = lane(), nj = (n + 31u) >> 5;
  const int sm = scale < 0.0f;
  const float ascale = sm ? -scale : scale;
  float sm_M = 0.0f, sm_iz = 1.0f;
  if (sm) {
    float mx = -__builtin_inff();
    for (u32 j = 0; j < nj; j++) {
      const u32 i = l + 32u * j;
      if (i < n) mx = __builtin_fmaxf(mx, lg[i]);
    }
    sm_M = wave_max_any(mx);
    float zs = 0.0f;
    for (u32 j = 0; j < nj; j++) {
      const u32 i = l + 32u * j;
      if (i < n) zs += __builtin_expf(lg[i] - sm_M);
    }
    sm_iz = 1.0f / wave_sum_all(zs);
  }
  u32 used = 0u, myid = 0u;
  float myw = 0.0f, sum = 0.0f;
  for (u32 k = 0; k < K; k++) {
    float bv = -__builtin_inff(), bs = 0.0f;
    u32 bi = 0xFFFFFFFFu;
    for (u32 j = 0; j < nj; j++) { /* the lane's best: its smallest index first */
      const u32 i = l + 32u * j;
      if (i < n && !((used >> j) & 1u)) {
        const float sg = sm ? __builtin_expf(lg[i] - sm_M) * sm_iz : 1.0f / (1.0f + __builtin_expf(-lg[i]));
        const float c = bias ? sg + bias[i] : sg;
        if (better(c, i, bv, bi)) bv = c, bi = i, bs = sg;
      }
    }
    for (u32 m = 16u; m >= 1u; m >>= 1) { /* the wave's best (ties: the smaller index) */
      const float ov = shfl_xor_f(bv, m), os = shfl_xor_f(bs, m);
      const u32 oi = (u32)__builtin_amdgcn_ds_bpermute((int)((l ^ m) << 2), (int)bi);
      if (better(ov, oi, bv, bi)) bv = ov, bi = oi, bs = os;
    }
    if ((bi & 31u) == l) used |= 1u << (bi >> 5);
    if (l == k) myid = bi, myw = bs;
    sum += bs;
  }
  const float inv = 1.0f / (sum + 1e-20f);
  if (l < K) out[l] = myid, ((G float *)out)[K + l] = myw * inv * ascale;
}

/* out = res + sum over slots k of weight_k y_k (fma, slot order). */
/* Decode attention, grouped (flint): workgroup kh * nsplit + s does the
 * G = n_head / n_kv q heads of kv head kh (G <= 8, hd <= 128, hd % 8 == 0)
 * over the positions p0 + s ch .. (n <= ch <= 256 of them; K/V of position p
 * in row p % len). One thread per position for the scores (its K row read
 * once for the G heads, 64 dims of loads together), one wave per head for
 * the softmax; P V: one thread per dim and position parity, all G heads. One split: the output directly (sinks as ie_attn_sw);
 * else partial results (M, L, o) per q head and the last workgroup of kv
 * head kh merges, with the arithmetic of the ie_attn_sw merge. */
static LDS float ag_q[8][128]; /* q, then the P V sums of the odd positions */
static LDS float ag_c[8];      /* per pass: the rescale of each head's O and sum */
typedef kvt ag_kv8 __attribute__((ext_vector_type(8)));
/* The value of v in a register here: the loads before it, one wait for all
 * of them (the compiler would wait for each load before its use). */
#define AG_HOLD(v) __asm__ volatile("" : "+v"(v))
#define AG_QH (*(LDSP f16(*)[8][128]) & ag_q[0][0])       /* q in f16: hi (fp16 KV) */
#define AG_QL (*(LDSP f16(*)[8][128]) & ag_q[4][0])       /* and lo */
_Static_assert(NT * 4u == 8u * 128u, "ie_attn_gq: 4 q values per thread");
#define AG_SC at_o /* the scores, then the weights: [head][position] */
KERNEL_CALL ie_attn_gq(const G float *q, const G kvt *kc, const G kvt *vc, G float *part, G float *out, u32 p0, u32 np,
                  u32 len, u32 hd, u32 n_head, u32 n_kv, u32 nsplit, u32 ch, G u32 *count, G u8 *oq, const G float *sinks) {
  const u32 kh = wgid() / nsplit, s = wgid() % nsplit, ng = n_head / n_kv, kvd = n_kv * hd, t = tid();
  const float scale = 1.0f / __builtin_sqrtf((float)hd);
#ifndef IE_KV_F32
  /* the scores with WMMA (f16 x f16 -> f32): S^T = Q K^T, Q rows = the heads
   * (q = hi + lo, two f16, so the products are those of q in f32 to about
   * 2^-22), K columns = 16 positions. Lane layout as ie_attn_fa: A lane l
   * head l % 16, dims 8 (l / 16) .. + 7 of the 16 of a step; B lane l the
   * position l % 16, the same dims; D lane l, v: head 8 (l / 16) + v. */
#pragma unroll
  for (u32 x = 0; x < 4u; x++) {
    const u32 i = t + NT * x, ok = (i >> 7) < ng && (i & 127u) < hd;
    const float qv = q[ok ? (kh * ng + (i >> 7)) * hd + (i & 127u) : 0u];
    const f16 hi = ok ? (f16)qv : (f16)0.0f;
    AG_QH[i >> 7][i & 127u] = hi, AG_QL[i >> 7][i & 127u] = ok ? (f16)(qv - (float)hi) : (f16)0.0f;
  }
  barrier();
  /* the chunk of this split (na <= ch positions) in passes of 256: the
   * running maximum and sum per head (wave w < ng), O rescaled per pass */
  const u32 a0 = s * ch, na = a0 + ch < np ? ch : np - a0;
  float o[8], Mr = -__builtin_inff(), Lr = 0.0f;
  for (u32 g = 0; g < 8u; g++) o[g] = 0.0f;
  for (u32 sb = 0; sb < na; sb += 256u) {
  const u32 n = na - sb < 256u ? na - sb : 256u, r0 = (p0 + a0 + sb) % len;
  {
    const u32 l = lane(), rl = l & 15u, hl = l >> 4;
    const v8f zero = (v8f){0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    const h8 hz = (h8){0, 0, 0, 0, 0, 0, 0, 0};
    for (u32 tb = 16u * (t >> 5); tb < n; tb += 128u) { /* 16 positions per wave */
      const u32 pi = tb + rl < n ? tb + rl : 0u, r = r0 + pi, slot = r < len ? r : r - len;
      const G kvt *k = kc + (unsigned long)slot * kvd + kh * hd;
      h8 kb[8];
#pragma unroll
      for (u32 st = 0; st < 8u; st++) { /* past hd: dim 0 (q is 0 there) */
        const u32 c = 16u * st + 8u * hl;
        kb[st] = *(const G h8 *)(k + (c < hd ? c : 0u));
      }
#pragma unroll
      for (u32 st = 0; st < 8u; st++) AG_HOLD(kb[st]);
      v8f acc = zero;
#pragma unroll
      for (u32 st = 0; st < 8u; st++) {
        if (16u * st >= hd) break;
        const u32 c = 16u * st + 8u * hl;
        const h8 ah = rl < 8u ? *(const LDSP h8 *)(&AG_QH[rl & 7u][c & 127u]) : hz;
        const h8 al = rl < 8u ? *(const LDSP h8 *)(&AG_QL[rl & 7u][c & 127u]) : hz;
        acc = IE_WMMA_F16(ah, kb[st], acc);
        acc = IE_WMMA_F16(al, kb[st], acc);
      }
      if (hl == 0u && tb + rl < n)
#pragma unroll
        for (u32 v = 0; v < 8u; v++)
          if (v < ng) AG_SC[v][tb + rl] = acc[v] * scale;
    }
  }
#else
  { /* zero past the heads and dims: the score loop has constant bounds */
    float qq[4];
#pragma unroll
    for (u32 x = 0; x < 4u; x++) {
      const u32 i = t + NT * x, ok = (i >> 7) < ng && (i & 127u) < hd;
      qq[x] = q[ok ? (kh * ng + (i >> 7)) * hd + (i & 127u) : 0u];
    }
#pragma unroll
    for (u32 x = 0; x < 4u; x++) AG_HOLD(qq[x]);
#pragma unroll
    for (u32 x = 0; x < 4u; x++) {
      const u32 i = t + NT * x;
      ag_q[i >> 7][i & 127u] = (i >> 7) < ng && (i & 127u) < hd ? qq[x] : 0.0f;
    }
  }
  barrier();
  /* the chunk of this split (na <= ch positions) in passes of 256: the
   * running maximum and sum per head (wave w < ng), O rescaled per pass */
  const u32 a0 = s * ch, na = a0 + ch < np ? ch : np - a0;
  float o[8], Mr = -__builtin_inff(), Lr = 0.0f;
  for (u32 g = 0; g < 8u; g++) o[g] = 0.0f;
  for (u32 sb = 0; sb < na; sb += 256u) {
  const u32 n = na - sb < 256u ? na - sb : 256u, r0 = (p0 + a0 + sb) % len;
  if (t < n) {
    const u32 slot = r0 + t < len ? r0 + t : r0 + t - len;
    const G kvt *k = kc + (unsigned long)slot * kvd + kh * hd;
    float d[8];
    for (u32 g = 0; g < 8u; g++) d[g] = 0.0f;
    for (u32 c0 = 0; c0 < 128u; c0 += 64u) { /* 64 dims of the K row in registers: the loads together */
      ag_kv8 kk[8];
#pragma unroll
      for (u32 x = 0; x < 8u; x++) /* past hd: a valid row (dim 0), q is 0 there */
        kk[x] = *(const G ag_kv8 *)(k + (c0 + 8u * x < hd ? c0 + 8u * x : 0u));
#pragma unroll
      for (u32 x = 0; x < 8u; x++) AG_HOLD(kk[x]);
#pragma unroll
      for (u32 x = 0; x < 8u; x++)
#pragma unroll
        for (u32 g = 0; g < 8u; g++)
#pragma unroll
          for (u32 e = 0; e < 8u; e++) d[g] += ag_q[g][c0 + 8u * x + e] * (float)kk[x][e];
      if (c0 + 64u >= hd) break;
    }
    for (u32 g = 0; g < 8u; g++)
      if (g < ng) AG_SC[g][t] = d[g] * scale;
  }
#endif
  barrier();
  const u32 w = t >> 5, l = lane();
  if (w < ng) { /* one pass (na <= 256): M = the maximum, c = 0, Lr = the sum, as before */
    float mx = -__builtin_inff();
    for (u32 i = l; i < n; i += 32u) mx = __builtin_fmaxf(mx, AG_SC[w][i]);
    mx = wave_max_any(mx);
    const float M = __builtin_fmaxf(Mr, mx), c = __builtin_expf(Mr - M);
    float sm = 0.0f;
    for (u32 i = l; i < n; i += 32u) {
      const float e = __builtin_expf(AG_SC[w][i] - M);
      AG_SC[w][i] = e;
      sm += e;
    }
    sm = wave_sum_all(sm);
    Lr = Lr * c + sm, Mr = M;
    if (l == 0u) ag_c[w] = c;
  }
  barrier();
  /* P V: thread t the dim t & 127 of all heads, positions of parity t >> 7,
   * 16 V loads together; then the odd sums through ag_q */
  const u32 dd = t & 127u, par = t >> 7;
  if (sb)
    for (u32 g = 0; g < 8u; g++)
      if (g < ng) o[g] *= ag_c[g];
  if (dd < hd) {
    const G kvt *v = vc + kh * hd + dd;
    for (u32 i0 = par; i0 < n; i0 += 32u) {
      kvt vh[16];
#pragma unroll
      for (u32 x = 0; x < 16u; x++) { /* past n: a valid row (r0), weight 0 */
        const u32 i = i0 + 2u * x, r = r0 + (i < n ? i : 0u), slot = r < len ? r : r - len;
        vh[x] = v[(unsigned long)slot * kvd];
      }
#pragma unroll
      for (u32 x = 0; x < 16u; x++) AG_HOLD(vh[x]);
#pragma unroll
      for (u32 x = 0; x < 16u; x++) {
        const u32 i = i0 + 2u * x, ic = i < n ? i : 0u;
        const float vv = i < n ? (float)vh[x] : 0.0f;
#pragma unroll
        for (u32 g = 0; g < 8u; g++)
          if (g < ng) o[g] += AG_SC[g][ic] * vv;
      }
    }
  }
  if (sb + 256u < na) barrier(); /* AG_SC and ag_c: the next pass (the last: the barrier below) */
  }
  if (t < 8u * 32u && (t >> 5) < ng && lane() == 0u) at_m[t >> 5] = Mr, at_l[t >> 5] = Lr;
  const u32 dd = t & 127u, par = t >> 7;
  barrier(); /* every thread is done with ag_q (the scores) */
  if (par == 1u && dd < hd)
    for (u32 g = 0; g < 8u; g++)
      if (g < ng) ag_q[g][dd] = o[g];
  barrier();
  if (par == 1u) { /* the merge below: every thread meets at its barriers */
    if (nsplit == 1u) return;
  } else if (dd < hd)
    for (u32 g = 0; g < 8u; g++)
      if (g < ng) o[g] += ag_q[g][dd];
  if (nsplit == 1u) {
    for (u32 g = 0; g < 8u; g++) { /* constant bounds: o in registers */
      if (g >= ng) break;
      const u32 h = kh * ng + g;
      const float M = at_m[g], sk = sinks ? sinks[h] : -__builtin_inff(), M2 = __builtin_fmaxf(sk, M);
      const float wt = __builtin_expf(M - M2);
      float L2 = 0.0f + at_l[g] * wt;
      if (sinks) L2 += __builtin_expf(sk - M2);
      if (dd < hd) {
        const float r = (0.0f + o[g] * wt) / L2;
        out[h * hd + dd] = r;
        if (oq) quant_wave(r, (h * hd + dd) >> 5, oq, (n_head * hd) >> 5);
      }
    }
    return;
  }
  if (par == 0u)
    for (u32 g = 0; g < 8u; g++) { /* constant bounds: o in registers */
      if (g >= ng) break;
      const u32 h = kh * ng + g;
      G float *pp = part + (unsigned long)(h * nsplit + s) * (hd + 2u);
      if (dd < hd) pp[2u + dd] = o[g];
      if (dd == 0u) pp[0] = at_m[g], pp[1] = at_l[g];
    }
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
  barrier();
  if (t == 0u) at_last = __scoped_atomic_fetch_add(&count[kh], 1u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE) == nsplit - 1u;
  barrier();
  if (!at_last) return;
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
  for (u32 g = 0; g < ng; g++) {
    const u32 h = kh * ng + g;
    G float *ph = part + (unsigned long)h * nsplit * (hd + 2u);
    const float sk = sinks ? sinks[h] : -__builtin_inff();
    float mv = sk;
    for (u32 x = t; x < nsplit; x += NT) mv = __builtin_fmaxf(mv, ph[x * (hd + 2u)]);
    const float M2 = wg_max(mv);
    float lv = 0.0f;
    for (u32 x = t; x < nsplit; x += NT) {
      const float wt = __builtin_expf(ph[x * (hd + 2u)] - M2);
      ph[x * (hd + 2u)] = wt;
      lv += ph[x * (hd + 2u) + 1u] * wt;
    }
    float L2 = wg_sum(lv);
    if (sinks) L2 += __builtin_expf(sk - M2);
    if (t < hd) {
      float r = 0.0f;
      for (u32 x = 0; x < nsplit; x++) r += ph[x * (hd + 2u) + 2u + t] * ph[x * (hd + 2u)];
      r = r / L2;
      out[h * hd + t] = r;
      if (oq) quant_wave(r, (h * hd + t) >> 5, oq, (n_head * hd) >> 5);
    }
  }
  if (t == 0u) count[kh] = 0u;
}


/* Vectorized 4-dims/thread ScatterMoE FP16 combine with optional fused shared-expert gate scaling.
 * Grid (((n >> 2) + 255) / 256, T), block 256. 64-bit f16x4 loads + 128-bit float4 res/out. */
typedef f16 ms_h4 __attribute__((ext_vector_type(4)));
KERNEL ie_moe_sum_f16v4(const G f16 *y, G float *out, const G u32 *route, const G float *res, const G float *sg_vec,
                        u32 n, u32 K, u32 ys, u32 os, u32 rts, u32 rs) {
  const u32 j4 = (wgid() * NT + tid()) << 2u;
  if (j4 >= n) return;
  const u32 tok = tokid();
  y = (const G f16 *)((const G u8 *)y + (unsigned long)tok * ys);
  out = (G float *)((G u8 *)out + (unsigned long)tok * os);
  route = (const G u32 *)((const G u8 *)route + (unsigned long)tok * rts);
  res = res ? (const G float *)((const G u8 *)res + (unsigned long)tok * rs) : res;
  const G float *w = (const G float *)(route + K);
  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
  for (u32 k = 0; k < K; k++) {
    const float wk = w[k];
    const ms_h4 yk = *(const G ms_h4 *)(y + (unsigned long)k * n + j4);
    const f32x4 yf = __builtin_convertvector(yk, f32x4);
    a0 = __builtin_fmaf(wk, yf.x, a0);
    a1 = __builtin_fmaf(wk, yf.y, a1);
    a2 = __builtin_fmaf(wk, yf.z, a2);
    a3 = __builtin_fmaf(wk, yf.w, a3);
  }
  f32x4 out4 = (f32x4){a0, a1, a2, a3};
  if (res) {
    const f32x4 rv = *(const G f32x4 *)(res + j4);
    if (sg_vec) {
      const float sg = sg_vec[tok];
      out4 += rv * sg;
    } else {
      out4 += rv;
    }
  }
  *(G f32x4 *)(out + j4) = out4;
}

/* Vectorized 4-dims/thread FP32 MoE combine (bitwise exact vs ie_moe_sum) with optional fused shexp gate scaling. */
KERNEL ie_moe_sum_f32v4(const G float *y, G float *out, const G u32 *route, const G float *res, const G float *sg_vec,
                        u32 n, u32 K, u32 ys, u32 os, u32 rts, u32 rs) {
  const u32 j4 = (wgid() * NT + tid()) << 2u;
  if (j4 >= n) return;
  const u32 tok = tokid();
  y = (const G float *)((const G u8 *)y + (unsigned long)tok * ys);
  out = (G float *)((G u8 *)out + (unsigned long)tok * os);
  route = (const G u32 *)((const G u8 *)route + (unsigned long)tok * rts);
  res = res ? (const G float *)((const G u8 *)res + (unsigned long)tok * rs) : res;
  const G float *w = (const G float *)(route + K);
  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
  for (u32 k = 0; k < K; k++) {
    const float wk = w[k];
    const f32x4 yf = *(const G f32x4 *)(y + (unsigned long)k * n + j4);
    a0 = __builtin_fmaf(wk, yf.x, a0);
    a1 = __builtin_fmaf(wk, yf.y, a1);
    a2 = __builtin_fmaf(wk, yf.z, a2);
    a3 = __builtin_fmaf(wk, yf.w, a3);
  }
  f32x4 out4 = (f32x4){a0, a1, a2, a3};
  if (res) {
    const f32x4 rv = *(const G f32x4 *)(res + j4);
    if (sg_vec) {
      const float sg = sg_vec[tok];
      out4 += rv * sg;
    } else {
      out4 += rv;
    }
  }
  *(G f32x4 *)(out + j4) = out4;
}

KERNEL ie_moe_sum(const G float *y, G float *out, const G u32 *route, const G float *res, u32 n, u32 K, u32 ys, u32 os,
                  u32 rts, u32 rs) {
  const u32 j = wgid() * NT + tid();
  if (j >= n) return;
  /* token tokid(): the strides in bytes (grid y; decode: one token) */
  y = TOKC(y, ys), out = TOK(out, os), route = TOKC(route, rts), res = res ? TOKC(res, rs) : res;
  const G float *w = (const G float *)(route + K);
  float acc = 0.0f;
  for (u32 k = 0; k < K; k++) acc = __builtin_fmaf(w[k], y[(unsigned long)k * n + j], acc);
  out[j] = res ? res[j] + acc : acc;
}

/* As ie_qkn_rope_kv, for heads of qstr floats (flint: q heads of hd, no
 * gate): q head h at qkv + h qstr, key head h at qkv + nq qstr + h hd, value
 * head h at qkv + nq qstr + nkv hd + h hd. nrot = 0: no RoPE. kc, vc: the
 * cache rows of this position. One token. */
KERNEL ie_qkn_rope_kv2(const G float *qkv, G float *qo, G kvt *kc, G kvt *vc, const G float *qw, const G float *kw,
                       const G float *cs, const G float *sn, u32 nq, u32 nkv, u32 hd, u32 nrot, float eps, u32 qstr,
                       u32 ins, u32 qos, u32 pos0, u32 len, u32 h2r) {
  /* token tokid() of a chunk (grid y): position pos0 + tokid(); kc, vc: row 0
   * of the layer (its K/V in row p % len); cs, sn: the tables (h2r per position) */
  const u32 g = wgid(), t = tid(), pp = pos0 + tokid();
  qkv = TOKC(qkv, ins), qo = TOK(qo, qos);
  kc += (unsigned long)(pp % len) * nkv * hd, vc += (unsigned long)(pp % len) * nkv * hd;
  cs += (unsigned long)pp * h2r, sn += (unsigned long)pp * h2r;
  const G float *kb = qkv + nq * qstr;
  if (g >= nq + nkv) { /* value head */
    const u32 h = g - nq - nkv;
    if (t < hd) vc[h * hd + t] = kb[nkv * hd + h * hd + t];
    return;
  }
  const int is_k = g >= nq;
  const u32 h = is_k ? g - nq : g;
  const G float *src = is_k ? kb + h * hd : qkv + h * qstr;
  const G float *w = is_k ? kw : qw;
  const float x = t < hd ? src[t] : 0.0f;
  const float ss = wg_sum(x * x);
  const float y = x * (1.0f / __builtin_sqrtf(ss / (float)hd + eps)) * (t < hd ? w[t] : 0.0f);
  if (t < hd) qk_buf[t] = y;
  barrier();
  float r = y;
  const u32 h2 = nrot >> 1;
  if (t < nrot) {
    const u32 i = t < h2 ? t : t - h2;
    const float a = qk_buf[i], b = qk_buf[i + h2];
    r = t < h2 ? a * cs[i] - b * sn[i] : a * sn[i] + b * cs[i];
  }
  if (t < hd) {
    if (is_k) kc[h * hd + t] = (kvt)r;
    else qo[h * hd + t] = r;
  }
}

/* Decode attention over the np positions p0 .. p0 + np - 1 (a window), the
 * K/V of position p in row p % len of kc, vc (a ring, or len >= all
 * positions). As ie_attn_split: workgroup h * nsplit + s does the positions
 * p0 + s ch .. (ch of them) with 8 waves, the last workgroup of head h
 * merges. sinks (or NULL): logit sinks[h] in the softmax denominator only. */
KERNEL ie_attn_sw(const G float *q, const G kvt *kc, const G kvt *vc, G float *part, G float *out, u32 p0, u32 np,
                  u32 len, u32 hd, u32 n_head, u32 n_kv, u32 nsplit, u32 ch, G u32 *count, G u8 *oq, const G float *sinks) {
  const u32 h = wgid() / nsplit, s = wgid() % nsplit;
  const u32 kh = h / (n_head / n_kv), kvd = n_kv * hd;
  const u32 w = tid() >> 5, l = lane();
  const float scale = 1.0f / __builtin_sqrtf((float)hd);
  float qv[8], acc[8];
  for (u32 j = 0; j < 8u; j++) {
    const u32 i = l + 32u * j;
    qv[j] = i < hd ? q[h * hd + i] : 0.0f;
    acc[j] = 0.0f;
  }
  float m = -__builtin_inff(), sum = 0.0f;
  const u32 a0 = s * ch, a1 = a0 + ch < np ? a0 + ch : np;
  for (u32 a = a0 + w; a < a1; a += 8u) {
    const u32 slot = (p0 + a) % len;
    const G kvt *k = kc + (unsigned long)slot * kvd + kh * hd;
    const G kvt *v = vc + (unsigned long)slot * kvd + kh * hd;
    float d = 0.0f;
    for (u32 j = 0; j < 8u; j++)
      if (l + 32u * j < hd) d += qv[j] * (float)k[l + 32u * j];
    d = wave_sum_all(d);
    d *= scale;
    const float mn = __builtin_fmaxf(m, d), c = __builtin_expf(m - mn), e = __builtin_expf(d - mn);
    sum = sum * c + e;
    for (u32 j = 0; j < 8u; j++)
      if (l + 32u * j < hd) acc[j] = acc[j] * c + e * (float)v[l + 32u * j];
    m = mn;
  }
  if (l == 0u) at_m[w] = m, at_l[w] = sum;
  for (u32 j = 0; j < 8u; j++)
    if (l + 32u * j < hd) at_o[w][l + 32u * j] = acc[j];
  barrier();
  float M = at_m[0];
  for (u32 x = 1; x < 8u; x++) M = __builtin_fmaxf(M, at_m[x]);
  if (nsplit == 1u) { /* one split: the output directly (no partial results,
                       * no count), with the same arithmetic as the merge below */
    const float sk = sinks ? sinks[h] : -__builtin_inff(), M2 = __builtin_fmaxf(sk, M);
    const float wt = __builtin_expf(M - M2);
    float L = 0.0f;
    for (u32 x = 0; x < 8u; x++) L += at_m[x] == -__builtin_inff() ? 0.0f : at_l[x] * __builtin_expf(at_m[x] - M);
    float L2 = 0.0f + L * wt;
    if (sinks) L2 += __builtin_expf(sk - M2);
    if (tid() < hd) {
      float o = 0.0f;
      for (u32 x = 0; x < 8u; x++) o += at_m[x] == -__builtin_inff() ? 0.0f : at_o[x][tid()] * __builtin_expf(at_m[x] - M);
      o = (0.0f + o * wt) / L2;
      out[h * hd + tid()] = o;
      if (oq) quant_wave(o, (h * hd + tid()) >> 5, oq, (n_head * hd) >> 5);
    }
    return;
  }
  G float *pp = part + (unsigned long)(h * nsplit + s) * (hd + 2u);
  if (tid() < hd) {
    float o = 0.0f;
    for (u32 x = 0; x < 8u; x++) o += at_m[x] == -__builtin_inff() ? 0.0f : at_o[x][tid()] * __builtin_expf(at_m[x] - M);
    pp[2u + tid()] = o;
  }
  if (tid() == 0u) {
    float L = 0.0f;
    for (u32 x = 0; x < 8u; x++) L += at_m[x] == -__builtin_inff() ? 0.0f : at_l[x] * __builtin_expf(at_m[x] - M);
    pp[0] = M;
    pp[1] = L;
  }
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
  barrier();
  if (tid() == 0u) at_last = __scoped_atomic_fetch_add(&count[h], 1u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE) == nsplit - 1u;
  barrier();
  if (!at_last) return;
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
  G float *ph = part + (unsigned long)h * nsplit * (hd + 2u);
  const float sk = sinks ? sinks[h] : -__builtin_inff();
  float mv = sk;
  for (u32 t = tid(); t < nsplit; t += NT) mv = __builtin_fmaxf(mv, ph[t * (hd + 2u)]);
  const float M2 = wg_max(mv);
  float lv = 0.0f;
  for (u32 t = tid(); t < nsplit; t += NT) {
    const float wt = __builtin_expf(ph[t * (hd + 2u)] - M2);
    ph[t * (hd + 2u)] = wt;
    lv += ph[t * (hd + 2u) + 1u] * wt;
  }
  float L2 = wg_sum(lv);
  if (sinks) L2 += __builtin_expf(sk - M2);
  if (tid() < hd) {
    float o = 0.0f;
    for (u32 t = 0; t < nsplit; t++) o += ph[t * (hd + 2u) + 2u + tid()] * ph[t * (hd + 2u)];
    o = o / L2;
    out[h * hd + tid()] = o;
    if (oq) quant_wave(o, (h * hd + tid()) >> 5, oq, (n_head * hd) >> 5);
  }
  if (tid() == 0u) count[h] = 0u;
}

/* Multi-token raw GEMV: the same row per wave, but each 256-weight block is
 * read once and dotted against up to 4 tokens' Q8 activations (weight bytes
 * are the prefill bound: without this every prompt token re-reads the whole
 * matrix). The integer work repeats per token - one grid expansion per token
 * next to one weight stream - and token t's result lands at y + t*ys (bytes).
 * No fused RMSNorm here: the caller keeps that as its own op. */
KERNEL_CALL ie_gemv_raw_q2k_tr(const G u8 *q, const G u8 *xq, G float *y, u32 rows, u32 nb, u32 T,
                               const G float *bias, const G float *res, const G float *nw, G float *ny, G u8 *nq,
                               float eps, G u32 *count, u32 xs, u32 ys, u32 rs) {
  (void)nw, (void)ny, (void)nq, (void)eps, (void)count; /* no fused norm */
  const u32 r = ie_gemv_row(wgid(), (u32)__builtin_amdgcn_readfirstlane(tid() >> 5)), l = lane();
  if (r >= rows || T == 0u) return;
  const u32 mb = nb / 8u, bs = ie_rq_bs(IE_RQ_Q2_K);
  const G u8 *row = q + (unsigned long)r * mb * bs;
  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
  for (u32 b = l; b < nb; b += 32u) { /* the row kernel's sub-block map: all 32 lanes busy */
    const u32 qb = b >> 3u, sb = b & 7u;
    const G u8 *blk = row + (unsigned long)qb * bs;
    if (T > 0u) a0 += ie_rq_dot_sub(IE_RQ_Q2_K, blk, xq, nb, qb, sb);
    if (T > 1u) a1 += ie_rq_dot_sub(IE_RQ_Q2_K, blk, xq + (unsigned long)xs, nb, qb, sb);
    if (T > 2u) a2 += ie_rq_dot_sub(IE_RQ_Q2_K, blk, xq + (unsigned long)2u * xs, nb, qb, sb);
    if (T > 3u) a3 += ie_rq_dot_sub(IE_RQ_Q2_K, blk, xq + (unsigned long)3u * xs, nb, qb, sb);
    if (T > 4u) a4 += ie_rq_dot_sub(IE_RQ_Q2_K, blk, xq + (unsigned long)4u * xs, nb, qb, sb);
    if (T > 5u) a5 += ie_rq_dot_sub(IE_RQ_Q2_K, blk, xq + (unsigned long)5u * xs, nb, qb, sb);
    if (T > 6u) a6 += ie_rq_dot_sub(IE_RQ_Q2_K, blk, xq + (unsigned long)6u * xs, nb, qb, sb);
    if (T > 7u) a7 += ie_rq_dot_sub(IE_RQ_Q2_K, blk, xq + (unsigned long)7u * xs, nb, qb, sb);
  }
  const float v0 = T > 0u ? wave_tree_f(a0) : 0.0f;
  const float v1 = T > 1u ? wave_tree_f(a1) : 0.0f;
  const float v2 = T > 2u ? wave_tree_f(a2) : 0.0f;
  const float v3 = T > 3u ? wave_tree_f(a3) : 0.0f;
  const float v4 = T > 4u ? wave_tree_f(a4) : 0.0f;
  const float v5 = T > 5u ? wave_tree_f(a5) : 0.0f;
  const float v6 = T > 6u ? wave_tree_f(a6) : 0.0f;
  const float v7 = T > 7u ? wave_tree_f(a7) : 0.0f;
  if (l == 0u) {
    G float *y0 = (G float *)((G u8 *)y);
    if (T > 0u) ((G float *)((G u8 *)y0 + 0ul * ys))[r] = epilogue(v0, r, bias, res ? (const G float *)((const G u8 *)res + 0ul * rs) : res);
    if (T > 1u) ((G float *)((G u8 *)y0 + ys))[r] = epilogue(v1, r, bias, res ? (const G float *)((const G u8 *)res + rs) : res);
    if (T > 2u) ((G float *)((G u8 *)y0 + 2ul * ys))[r] = epilogue(v2, r, bias, res ? (const G float *)((const G u8 *)res + 2ul * rs) : res);
    if (T > 3u) ((G float *)((G u8 *)y0 + 3ul * ys))[r] = epilogue(v3, r, bias, res ? (const G float *)((const G u8 *)res + 3ul * rs) : res);
    if (T > 4u) ((G float *)((G u8 *)y0 + 4ul * ys))[r] = epilogue(v4, r, bias, res ? (const G float *)((const G u8 *)res + 4ul * rs) : res);
    if (T > 5u) ((G float *)((G u8 *)y0 + 5ul * ys))[r] = epilogue(v5, r, bias, res ? (const G float *)((const G u8 *)res + 5ul * rs) : res);
    if (T > 6u) ((G float *)((G u8 *)y0 + 6ul * ys))[r] = epilogue(v6, r, bias, res ? (const G float *)((const G u8 *)res + 6ul * rs) : res);
    if (T > 7u) ((G float *)((G u8 *)y0 + 7ul * ys))[r] = epilogue(v7, r, bias, res ? (const G float *)((const G u8 *)res + 7ul * rs) : res);
  }
}
KERNEL_CALL ie_gemv_raw_iq2xxs_tr(const G u8 *q, const G u8 *xq, G float *y, u32 rows, u32 nb, u32 T,
                               const G float *bias, const G float *res, const G float *nw, G float *ny, G u8 *nq,
                               float eps, G u32 *count, u32 xs, u32 ys, u32 rs) {
  (void)nw, (void)ny, (void)nq, (void)eps, (void)count; /* no fused norm */
  const u32 r = ie_gemv_row(wgid(), (u32)__builtin_amdgcn_readfirstlane(tid() >> 5)), l = lane();
  if (r >= rows || T == 0u) return;
  const u32 mb = nb / 8u, bs = ie_rq_bs(IE_RQ_IQ2_XXS);
  const G u8 *row = q + (unsigned long)r * mb * bs;
  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
  for (u32 b = l; b < nb; b += 32u) { /* the row kernel's sub-block map: all 32 lanes busy */
    const u32 qb = b >> 3u, sb = b & 7u;
    const G u8 *blk = row + (unsigned long)qb * bs;
    if (T > 0u) a0 += ie_rq_dot_sub(IE_RQ_IQ2_XXS, blk, xq, nb, qb, sb);
    if (T > 1u) a1 += ie_rq_dot_sub(IE_RQ_IQ2_XXS, blk, xq + (unsigned long)xs, nb, qb, sb);
    if (T > 2u) a2 += ie_rq_dot_sub(IE_RQ_IQ2_XXS, blk, xq + (unsigned long)2u * xs, nb, qb, sb);
    if (T > 3u) a3 += ie_rq_dot_sub(IE_RQ_IQ2_XXS, blk, xq + (unsigned long)3u * xs, nb, qb, sb);
    if (T > 4u) a4 += ie_rq_dot_sub(IE_RQ_IQ2_XXS, blk, xq + (unsigned long)4u * xs, nb, qb, sb);
    if (T > 5u) a5 += ie_rq_dot_sub(IE_RQ_IQ2_XXS, blk, xq + (unsigned long)5u * xs, nb, qb, sb);
    if (T > 6u) a6 += ie_rq_dot_sub(IE_RQ_IQ2_XXS, blk, xq + (unsigned long)6u * xs, nb, qb, sb);
    if (T > 7u) a7 += ie_rq_dot_sub(IE_RQ_IQ2_XXS, blk, xq + (unsigned long)7u * xs, nb, qb, sb);
  }
  const float v0 = T > 0u ? wave_tree_f(a0) : 0.0f;
  const float v1 = T > 1u ? wave_tree_f(a1) : 0.0f;
  const float v2 = T > 2u ? wave_tree_f(a2) : 0.0f;
  const float v3 = T > 3u ? wave_tree_f(a3) : 0.0f;
  const float v4 = T > 4u ? wave_tree_f(a4) : 0.0f;
  const float v5 = T > 5u ? wave_tree_f(a5) : 0.0f;
  const float v6 = T > 6u ? wave_tree_f(a6) : 0.0f;
  const float v7 = T > 7u ? wave_tree_f(a7) : 0.0f;
  if (l == 0u) {
    G float *y0 = (G float *)((G u8 *)y);
    if (T > 0u) ((G float *)((G u8 *)y0 + 0ul * ys))[r] = epilogue(v0, r, bias, res ? (const G float *)((const G u8 *)res + 0ul * rs) : res);
    if (T > 1u) ((G float *)((G u8 *)y0 + ys))[r] = epilogue(v1, r, bias, res ? (const G float *)((const G u8 *)res + rs) : res);
    if (T > 2u) ((G float *)((G u8 *)y0 + 2ul * ys))[r] = epilogue(v2, r, bias, res ? (const G float *)((const G u8 *)res + 2ul * rs) : res);
    if (T > 3u) ((G float *)((G u8 *)y0 + 3ul * ys))[r] = epilogue(v3, r, bias, res ? (const G float *)((const G u8 *)res + 3ul * rs) : res);
    if (T > 4u) ((G float *)((G u8 *)y0 + 4ul * ys))[r] = epilogue(v4, r, bias, res ? (const G float *)((const G u8 *)res + 4ul * rs) : res);
    if (T > 5u) ((G float *)((G u8 *)y0 + 5ul * ys))[r] = epilogue(v5, r, bias, res ? (const G float *)((const G u8 *)res + 5ul * rs) : res);
    if (T > 6u) ((G float *)((G u8 *)y0 + 6ul * ys))[r] = epilogue(v6, r, bias, res ? (const G float *)((const G u8 *)res + 6ul * rs) : res);
    if (T > 7u) ((G float *)((G u8 *)y0 + 7ul * ys))[r] = epilogue(v7, r, bias, res ? (const G float *)((const G u8 *)res + 7ul * rs) : res);
  }
}
KERNEL_CALL ie_gemv_raw_iq2xs_tr(const G u8 *q, const G u8 *xq, G float *y, u32 rows, u32 nb, u32 T,
                               const G float *bias, const G float *res, const G float *nw, G float *ny, G u8 *nq,
                               float eps, G u32 *count, u32 xs, u32 ys, u32 rs) {
  (void)nw, (void)ny, (void)nq, (void)eps, (void)count; /* no fused norm */
  const u32 r = ie_gemv_row(wgid(), (u32)__builtin_amdgcn_readfirstlane(tid() >> 5)), l = lane();
  if (r >= rows || T == 0u) return;
  const u32 mb = nb / 8u, bs = ie_rq_bs(IE_RQ_IQ2_XS);
  const G u8 *row = q + (unsigned long)r * mb * bs;
  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
  for (u32 b = l; b < nb; b += 32u) { /* the row kernel's sub-block map: all 32 lanes busy */
    const u32 qb = b >> 3u, sb = b & 7u;
    const G u8 *blk = row + (unsigned long)qb * bs;
    if (T > 0u) a0 += ie_rq_dot_sub(IE_RQ_IQ2_XS, blk, xq, nb, qb, sb);
    if (T > 1u) a1 += ie_rq_dot_sub(IE_RQ_IQ2_XS, blk, xq + (unsigned long)xs, nb, qb, sb);
    if (T > 2u) a2 += ie_rq_dot_sub(IE_RQ_IQ2_XS, blk, xq + (unsigned long)2u * xs, nb, qb, sb);
    if (T > 3u) a3 += ie_rq_dot_sub(IE_RQ_IQ2_XS, blk, xq + (unsigned long)3u * xs, nb, qb, sb);
    if (T > 4u) a4 += ie_rq_dot_sub(IE_RQ_IQ2_XS, blk, xq + (unsigned long)4u * xs, nb, qb, sb);
    if (T > 5u) a5 += ie_rq_dot_sub(IE_RQ_IQ2_XS, blk, xq + (unsigned long)5u * xs, nb, qb, sb);
    if (T > 6u) a6 += ie_rq_dot_sub(IE_RQ_IQ2_XS, blk, xq + (unsigned long)6u * xs, nb, qb, sb);
    if (T > 7u) a7 += ie_rq_dot_sub(IE_RQ_IQ2_XS, blk, xq + (unsigned long)7u * xs, nb, qb, sb);
  }
  const float v0 = T > 0u ? wave_tree_f(a0) : 0.0f;
  const float v1 = T > 1u ? wave_tree_f(a1) : 0.0f;
  const float v2 = T > 2u ? wave_tree_f(a2) : 0.0f;
  const float v3 = T > 3u ? wave_tree_f(a3) : 0.0f;
  const float v4 = T > 4u ? wave_tree_f(a4) : 0.0f;
  const float v5 = T > 5u ? wave_tree_f(a5) : 0.0f;
  const float v6 = T > 6u ? wave_tree_f(a6) : 0.0f;
  const float v7 = T > 7u ? wave_tree_f(a7) : 0.0f;
  if (l == 0u) {
    G float *y0 = (G float *)((G u8 *)y);
    if (T > 0u) ((G float *)((G u8 *)y0 + 0ul * ys))[r] = epilogue(v0, r, bias, res ? (const G float *)((const G u8 *)res + 0ul * rs) : res);
    if (T > 1u) ((G float *)((G u8 *)y0 + ys))[r] = epilogue(v1, r, bias, res ? (const G float *)((const G u8 *)res + rs) : res);
    if (T > 2u) ((G float *)((G u8 *)y0 + 2ul * ys))[r] = epilogue(v2, r, bias, res ? (const G float *)((const G u8 *)res + 2ul * rs) : res);
    if (T > 3u) ((G float *)((G u8 *)y0 + 3ul * ys))[r] = epilogue(v3, r, bias, res ? (const G float *)((const G u8 *)res + 3ul * rs) : res);
    if (T > 4u) ((G float *)((G u8 *)y0 + 4ul * ys))[r] = epilogue(v4, r, bias, res ? (const G float *)((const G u8 *)res + 4ul * rs) : res);
    if (T > 5u) ((G float *)((G u8 *)y0 + 5ul * ys))[r] = epilogue(v5, r, bias, res ? (const G float *)((const G u8 *)res + 5ul * rs) : res);
    if (T > 6u) ((G float *)((G u8 *)y0 + 6ul * ys))[r] = epilogue(v6, r, bias, res ? (const G float *)((const G u8 *)res + 6ul * rs) : res);
    if (T > 7u) ((G float *)((G u8 *)y0 + 7ul * ys))[r] = epilogue(v7, r, bias, res ? (const G float *)((const G u8 *)res + 7ul * rs) : res);
  }
}
KERNEL_CALL ie_gemv_raw_iq3xxs_tr(const G u8 *q, const G u8 *xq, G float *y, u32 rows, u32 nb, u32 T,
                               const G float *bias, const G float *res, const G float *nw, G float *ny, G u8 *nq,
                               float eps, G u32 *count, u32 xs, u32 ys, u32 rs) {
  (void)nw, (void)ny, (void)nq, (void)eps, (void)count; /* no fused norm */
  const u32 r = ie_gemv_row(wgid(), (u32)__builtin_amdgcn_readfirstlane(tid() >> 5)), l = lane();
  if (r >= rows || T == 0u) return;
  const u32 mb = nb / 8u, bs = ie_rq_bs(IE_RQ_IQ3_XXS);
  const G u8 *row = q + (unsigned long)r * mb * bs;
  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
  for (u32 b = l; b < nb; b += 32u) { /* the row kernel's sub-block map: all 32 lanes busy */
    const u32 qb = b >> 3u, sb = b & 7u;
    const G u8 *blk = row + (unsigned long)qb * bs;
    if (T > 0u) a0 += ie_rq_dot_sub(IE_RQ_IQ3_XXS, blk, xq, nb, qb, sb);
    if (T > 1u) a1 += ie_rq_dot_sub(IE_RQ_IQ3_XXS, blk, xq + (unsigned long)xs, nb, qb, sb);
    if (T > 2u) a2 += ie_rq_dot_sub(IE_RQ_IQ3_XXS, blk, xq + (unsigned long)2u * xs, nb, qb, sb);
    if (T > 3u) a3 += ie_rq_dot_sub(IE_RQ_IQ3_XXS, blk, xq + (unsigned long)3u * xs, nb, qb, sb);
    if (T > 4u) a4 += ie_rq_dot_sub(IE_RQ_IQ3_XXS, blk, xq + (unsigned long)4u * xs, nb, qb, sb);
    if (T > 5u) a5 += ie_rq_dot_sub(IE_RQ_IQ3_XXS, blk, xq + (unsigned long)5u * xs, nb, qb, sb);
    if (T > 6u) a6 += ie_rq_dot_sub(IE_RQ_IQ3_XXS, blk, xq + (unsigned long)6u * xs, nb, qb, sb);
    if (T > 7u) a7 += ie_rq_dot_sub(IE_RQ_IQ3_XXS, blk, xq + (unsigned long)7u * xs, nb, qb, sb);
  }
  const float v0 = T > 0u ? wave_tree_f(a0) : 0.0f;
  const float v1 = T > 1u ? wave_tree_f(a1) : 0.0f;
  const float v2 = T > 2u ? wave_tree_f(a2) : 0.0f;
  const float v3 = T > 3u ? wave_tree_f(a3) : 0.0f;
  const float v4 = T > 4u ? wave_tree_f(a4) : 0.0f;
  const float v5 = T > 5u ? wave_tree_f(a5) : 0.0f;
  const float v6 = T > 6u ? wave_tree_f(a6) : 0.0f;
  const float v7 = T > 7u ? wave_tree_f(a7) : 0.0f;
  if (l == 0u) {
    G float *y0 = (G float *)((G u8 *)y);
    if (T > 0u) ((G float *)((G u8 *)y0 + 0ul * ys))[r] = epilogue(v0, r, bias, res ? (const G float *)((const G u8 *)res + 0ul * rs) : res);
    if (T > 1u) ((G float *)((G u8 *)y0 + ys))[r] = epilogue(v1, r, bias, res ? (const G float *)((const G u8 *)res + rs) : res);
    if (T > 2u) ((G float *)((G u8 *)y0 + 2ul * ys))[r] = epilogue(v2, r, bias, res ? (const G float *)((const G u8 *)res + 2ul * rs) : res);
    if (T > 3u) ((G float *)((G u8 *)y0 + 3ul * ys))[r] = epilogue(v3, r, bias, res ? (const G float *)((const G u8 *)res + 3ul * rs) : res);
    if (T > 4u) ((G float *)((G u8 *)y0 + 4ul * ys))[r] = epilogue(v4, r, bias, res ? (const G float *)((const G u8 *)res + 4ul * rs) : res);
    if (T > 5u) ((G float *)((G u8 *)y0 + 5ul * ys))[r] = epilogue(v5, r, bias, res ? (const G float *)((const G u8 *)res + 5ul * rs) : res);
    if (T > 6u) ((G float *)((G u8 *)y0 + 6ul * ys))[r] = epilogue(v6, r, bias, res ? (const G float *)((const G u8 *)res + 6ul * rs) : res);
    if (T > 7u) ((G float *)((G u8 *)y0 + 7ul * ys))[r] = epilogue(v7, r, bias, res ? (const G float *)((const G u8 *)res + 7ul * rs) : res);
  }
}
KERNEL_CALL ie_gemv_raw_iq1s_tr(const G u8 *q, const G u8 *xq, G float *y, u32 rows, u32 nb, u32 T,
                               const G float *bias, const G float *res, const G float *nw, G float *ny, G u8 *nq,
                               float eps, G u32 *count, u32 xs, u32 ys, u32 rs) {
  (void)nw, (void)ny, (void)nq, (void)eps, (void)count; /* no fused norm */
  const u32 r = ie_gemv_row(wgid(), (u32)__builtin_amdgcn_readfirstlane(tid() >> 5)), l = lane();
  if (r >= rows || T == 0u) return;
  const u32 mb = nb / 8u, bs = ie_rq_bs(IE_RQ_IQ1_S);
  const G u8 *row = q + (unsigned long)r * mb * bs;
  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
  for (u32 b = l; b < nb; b += 32u) { /* the row kernel's sub-block map: all 32 lanes busy */
    const u32 qb = b >> 3u, sb = b & 7u;
    const G u8 *blk = row + (unsigned long)qb * bs;
    if (T > 0u) a0 += ie_rq_dot_sub(IE_RQ_IQ1_S, blk, xq, nb, qb, sb);
    if (T > 1u) a1 += ie_rq_dot_sub(IE_RQ_IQ1_S, blk, xq + (unsigned long)xs, nb, qb, sb);
    if (T > 2u) a2 += ie_rq_dot_sub(IE_RQ_IQ1_S, blk, xq + (unsigned long)2u * xs, nb, qb, sb);
    if (T > 3u) a3 += ie_rq_dot_sub(IE_RQ_IQ1_S, blk, xq + (unsigned long)3u * xs, nb, qb, sb);
    if (T > 4u) a4 += ie_rq_dot_sub(IE_RQ_IQ1_S, blk, xq + (unsigned long)4u * xs, nb, qb, sb);
    if (T > 5u) a5 += ie_rq_dot_sub(IE_RQ_IQ1_S, blk, xq + (unsigned long)5u * xs, nb, qb, sb);
    if (T > 6u) a6 += ie_rq_dot_sub(IE_RQ_IQ1_S, blk, xq + (unsigned long)6u * xs, nb, qb, sb);
    if (T > 7u) a7 += ie_rq_dot_sub(IE_RQ_IQ1_S, blk, xq + (unsigned long)7u * xs, nb, qb, sb);
  }
  const float v0 = T > 0u ? wave_tree_f(a0) : 0.0f;
  const float v1 = T > 1u ? wave_tree_f(a1) : 0.0f;
  const float v2 = T > 2u ? wave_tree_f(a2) : 0.0f;
  const float v3 = T > 3u ? wave_tree_f(a3) : 0.0f;
  const float v4 = T > 4u ? wave_tree_f(a4) : 0.0f;
  const float v5 = T > 5u ? wave_tree_f(a5) : 0.0f;
  const float v6 = T > 6u ? wave_tree_f(a6) : 0.0f;
  const float v7 = T > 7u ? wave_tree_f(a7) : 0.0f;
  if (l == 0u) {
    G float *y0 = (G float *)((G u8 *)y);
    if (T > 0u) ((G float *)((G u8 *)y0 + 0ul * ys))[r] = epilogue(v0, r, bias, res ? (const G float *)((const G u8 *)res + 0ul * rs) : res);
    if (T > 1u) ((G float *)((G u8 *)y0 + ys))[r] = epilogue(v1, r, bias, res ? (const G float *)((const G u8 *)res + rs) : res);
    if (T > 2u) ((G float *)((G u8 *)y0 + 2ul * ys))[r] = epilogue(v2, r, bias, res ? (const G float *)((const G u8 *)res + 2ul * rs) : res);
    if (T > 3u) ((G float *)((G u8 *)y0 + 3ul * ys))[r] = epilogue(v3, r, bias, res ? (const G float *)((const G u8 *)res + 3ul * rs) : res);
    if (T > 4u) ((G float *)((G u8 *)y0 + 4ul * ys))[r] = epilogue(v4, r, bias, res ? (const G float *)((const G u8 *)res + 4ul * rs) : res);
    if (T > 5u) ((G float *)((G u8 *)y0 + 5ul * ys))[r] = epilogue(v5, r, bias, res ? (const G float *)((const G u8 *)res + 5ul * rs) : res);
    if (T > 6u) ((G float *)((G u8 *)y0 + 6ul * ys))[r] = epilogue(v6, r, bias, res ? (const G float *)((const G u8 *)res + 6ul * rs) : res);
    if (T > 7u) ((G float *)((G u8 *)y0 + 7ul * ys))[r] = epilogue(v7, r, bias, res ? (const G float *)((const G u8 *)res + 7ul * rs) : res);
  }
}
KERNEL_CALL ie_gemv_raw_iq2s_tr(const G u8 *q, const G u8 *xq, G float *y, u32 rows, u32 nb, u32 T,
                               const G float *bias, const G float *res, const G float *nw, G float *ny, G u8 *nq,
                               float eps, G u32 *count, u32 xs, u32 ys, u32 rs) {
  (void)nw, (void)ny, (void)nq, (void)eps, (void)count; /* no fused norm */
  const u32 r = ie_gemv_row(wgid(), (u32)__builtin_amdgcn_readfirstlane(tid() >> 5)), l = lane();
  if (r >= rows || T == 0u) return;
  const u32 mb = nb / 8u, bs = ie_rq_bs(IE_RQ_IQ2_S);
  const G u8 *row = q + (unsigned long)r * mb * bs;
  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
  for (u32 b = l; b < nb; b += 32u) { /* the row kernel's sub-block map: all 32 lanes busy */
    const u32 qb = b >> 3u, sb = b & 7u;
    const G u8 *blk = row + (unsigned long)qb * bs;
    if (T > 0u) a0 += ie_rq_dot_sub(IE_RQ_IQ2_S, blk, xq, nb, qb, sb);
    if (T > 1u) a1 += ie_rq_dot_sub(IE_RQ_IQ2_S, blk, xq + (unsigned long)xs, nb, qb, sb);
    if (T > 2u) a2 += ie_rq_dot_sub(IE_RQ_IQ2_S, blk, xq + (unsigned long)2u * xs, nb, qb, sb);
    if (T > 3u) a3 += ie_rq_dot_sub(IE_RQ_IQ2_S, blk, xq + (unsigned long)3u * xs, nb, qb, sb);
    if (T > 4u) a4 += ie_rq_dot_sub(IE_RQ_IQ2_S, blk, xq + (unsigned long)4u * xs, nb, qb, sb);
    if (T > 5u) a5 += ie_rq_dot_sub(IE_RQ_IQ2_S, blk, xq + (unsigned long)5u * xs, nb, qb, sb);
    if (T > 6u) a6 += ie_rq_dot_sub(IE_RQ_IQ2_S, blk, xq + (unsigned long)6u * xs, nb, qb, sb);
    if (T > 7u) a7 += ie_rq_dot_sub(IE_RQ_IQ2_S, blk, xq + (unsigned long)7u * xs, nb, qb, sb);
  }
  const float v0 = T > 0u ? wave_tree_f(a0) : 0.0f;
  const float v1 = T > 1u ? wave_tree_f(a1) : 0.0f;
  const float v2 = T > 2u ? wave_tree_f(a2) : 0.0f;
  const float v3 = T > 3u ? wave_tree_f(a3) : 0.0f;
  const float v4 = T > 4u ? wave_tree_f(a4) : 0.0f;
  const float v5 = T > 5u ? wave_tree_f(a5) : 0.0f;
  const float v6 = T > 6u ? wave_tree_f(a6) : 0.0f;
  const float v7 = T > 7u ? wave_tree_f(a7) : 0.0f;
  if (l == 0u) {
    G float *y0 = (G float *)((G u8 *)y);
    if (T > 0u) ((G float *)((G u8 *)y0 + 0ul * ys))[r] = epilogue(v0, r, bias, res ? (const G float *)((const G u8 *)res + 0ul * rs) : res);
    if (T > 1u) ((G float *)((G u8 *)y0 + ys))[r] = epilogue(v1, r, bias, res ? (const G float *)((const G u8 *)res + rs) : res);
    if (T > 2u) ((G float *)((G u8 *)y0 + 2ul * ys))[r] = epilogue(v2, r, bias, res ? (const G float *)((const G u8 *)res + 2ul * rs) : res);
    if (T > 3u) ((G float *)((G u8 *)y0 + 3ul * ys))[r] = epilogue(v3, r, bias, res ? (const G float *)((const G u8 *)res + 3ul * rs) : res);
    if (T > 4u) ((G float *)((G u8 *)y0 + 4ul * ys))[r] = epilogue(v4, r, bias, res ? (const G float *)((const G u8 *)res + 4ul * rs) : res);
    if (T > 5u) ((G float *)((G u8 *)y0 + 5ul * ys))[r] = epilogue(v5, r, bias, res ? (const G float *)((const G u8 *)res + 5ul * rs) : res);
    if (T > 6u) ((G float *)((G u8 *)y0 + 6ul * ys))[r] = epilogue(v6, r, bias, res ? (const G float *)((const G u8 *)res + 6ul * rs) : res);
    if (T > 7u) ((G float *)((G u8 *)y0 + 7ul * ys))[r] = epilogue(v7, r, bias, res ? (const G float *)((const G u8 *)res + 7ul * rs) : res);
  }
}
KERNEL_CALL ie_gemv_raw_iq1m_tr(const G u8 *q, const G u8 *xq, G float *y, u32 rows, u32 nb, u32 T,
                               const G float *bias, const G float *res, const G float *nw, G float *ny, G u8 *nq,
                               float eps, G u32 *count, u32 xs, u32 ys, u32 rs) {
  (void)nw, (void)ny, (void)nq, (void)eps, (void)count; /* no fused norm */
  const u32 r = ie_gemv_row(wgid(), (u32)__builtin_amdgcn_readfirstlane(tid() >> 5)), l = lane();
  if (r >= rows || T == 0u) return;
  const u32 mb = nb / 8u, bs = ie_rq_bs(IE_RQ_IQ1_M);
  const G u8 *row = q + (unsigned long)r * mb * bs;
  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
  for (u32 b = l; b < nb; b += 32u) { /* the row kernel's sub-block map: all 32 lanes busy */
    const u32 qb = b >> 3u, sb = b & 7u;
    const G u8 *blk = row + (unsigned long)qb * bs;
    if (T > 0u) a0 += ie_rq_dot_sub(IE_RQ_IQ1_M, blk, xq, nb, qb, sb);
    if (T > 1u) a1 += ie_rq_dot_sub(IE_RQ_IQ1_M, blk, xq + (unsigned long)xs, nb, qb, sb);
    if (T > 2u) a2 += ie_rq_dot_sub(IE_RQ_IQ1_M, blk, xq + (unsigned long)2u * xs, nb, qb, sb);
    if (T > 3u) a3 += ie_rq_dot_sub(IE_RQ_IQ1_M, blk, xq + (unsigned long)3u * xs, nb, qb, sb);
    if (T > 4u) a4 += ie_rq_dot_sub(IE_RQ_IQ1_M, blk, xq + (unsigned long)4u * xs, nb, qb, sb);
    if (T > 5u) a5 += ie_rq_dot_sub(IE_RQ_IQ1_M, blk, xq + (unsigned long)5u * xs, nb, qb, sb);
    if (T > 6u) a6 += ie_rq_dot_sub(IE_RQ_IQ1_M, blk, xq + (unsigned long)6u * xs, nb, qb, sb);
    if (T > 7u) a7 += ie_rq_dot_sub(IE_RQ_IQ1_M, blk, xq + (unsigned long)7u * xs, nb, qb, sb);
  }
  const float v0 = T > 0u ? wave_tree_f(a0) : 0.0f;
  const float v1 = T > 1u ? wave_tree_f(a1) : 0.0f;
  const float v2 = T > 2u ? wave_tree_f(a2) : 0.0f;
  const float v3 = T > 3u ? wave_tree_f(a3) : 0.0f;
  const float v4 = T > 4u ? wave_tree_f(a4) : 0.0f;
  const float v5 = T > 5u ? wave_tree_f(a5) : 0.0f;
  const float v6 = T > 6u ? wave_tree_f(a6) : 0.0f;
  const float v7 = T > 7u ? wave_tree_f(a7) : 0.0f;
  if (l == 0u) {
    G float *y0 = (G float *)((G u8 *)y);
    if (T > 0u) ((G float *)((G u8 *)y0 + 0ul * ys))[r] = epilogue(v0, r, bias, res ? (const G float *)((const G u8 *)res + 0ul * rs) : res);
    if (T > 1u) ((G float *)((G u8 *)y0 + ys))[r] = epilogue(v1, r, bias, res ? (const G float *)((const G u8 *)res + rs) : res);
    if (T > 2u) ((G float *)((G u8 *)y0 + 2ul * ys))[r] = epilogue(v2, r, bias, res ? (const G float *)((const G u8 *)res + 2ul * rs) : res);
    if (T > 3u) ((G float *)((G u8 *)y0 + 3ul * ys))[r] = epilogue(v3, r, bias, res ? (const G float *)((const G u8 *)res + 3ul * rs) : res);
    if (T > 4u) ((G float *)((G u8 *)y0 + 4ul * ys))[r] = epilogue(v4, r, bias, res ? (const G float *)((const G u8 *)res + 4ul * rs) : res);
    if (T > 5u) ((G float *)((G u8 *)y0 + 5ul * ys))[r] = epilogue(v5, r, bias, res ? (const G float *)((const G u8 *)res + 5ul * rs) : res);
    if (T > 6u) ((G float *)((G u8 *)y0 + 6ul * ys))[r] = epilogue(v6, r, bias, res ? (const G float *)((const G u8 *)res + 6ul * rs) : res);
    if (T > 7u) ((G float *)((G u8 *)y0 + 7ul * ys))[r] = epilogue(v7, r, bias, res ? (const G float *)((const G u8 *)res + 7ul * rs) : res);
  }
}









/* IQ3_S (3.44 bpw) natively: the model carries 44 of these tensors (2.9 B
 * parameters). Dequantised to Q8 at load they cost 3.1 GB of the 9.4 GB a
 * token streams; read as raw blocks they are 1.25 GB, which is the largest
 * single win left on this build. */
KERNEL_LOOP ie_gemv_raw_iq3s(const G u8 *q, const G u8 *xq, G float *y, u32 rows, u32 nb, u32 type,
                             const G float *bias, const G float *res, const G float *nw, G float *ny, G u8 *nq,
                             float eps, G u32 *count, u32 xs, u32 ys, u32 rs) {
  (void)type;
  const G u8 *x = TOKC(xq, xs);
  G float *yy = TOK(y, ys);
  const G float *rr = res ? (const G float *)((const G u8 *)res + (unsigned long)tokid() * rs) : res;
  gemv_rawq_rows(wgid(), q, x, yy, rows, nb, IE_RQ_IQ3_S, bias, rr);
  if (nw) gemv_norm_tail(yy, rows, nw, ny, nq, eps, count);
}


KERNEL_CALL ie_gemv_raw_iq3s_tr(const G u8 *q, const G u8 *xq, G float *y, u32 rows, u32 nb, u32 T,
                               const G float *bias, const G float *res, const G float *nw, G float *ny, G u8 *nq,
                               float eps, G u32 *count, u32 xs, u32 ys, u32 rs) {
  (void)nw, (void)ny, (void)nq, (void)eps, (void)count; /* no fused norm */
  const u32 r = ie_gemv_row(wgid(), (u32)__builtin_amdgcn_readfirstlane(tid() >> 5)), l = lane();
  if (r >= rows || T == 0u) return;
  const u32 mb = nb / 8u, bs = ie_rq_bs(IE_RQ_IQ3_S);
  const G u8 *row = q + (unsigned long)r * mb * bs;
  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
  for (u32 b = l; b < nb; b += 32u) { /* the row kernel's sub-block map: all 32 lanes busy */
    const u32 qb = b >> 3u, sb = b & 7u;
    const G u8 *blk = row + (unsigned long)qb * bs;
    if (T > 0u) a0 += ie_rq_dot_sub(IE_RQ_IQ3_S, blk, xq, nb, qb, sb);
    if (T > 1u) a1 += ie_rq_dot_sub(IE_RQ_IQ3_S, blk, xq + (unsigned long)xs, nb, qb, sb);
    if (T > 2u) a2 += ie_rq_dot_sub(IE_RQ_IQ3_S, blk, xq + (unsigned long)2u * xs, nb, qb, sb);
    if (T > 3u) a3 += ie_rq_dot_sub(IE_RQ_IQ3_S, blk, xq + (unsigned long)3u * xs, nb, qb, sb);
    if (T > 4u) a4 += ie_rq_dot_sub(IE_RQ_IQ3_S, blk, xq + (unsigned long)4u * xs, nb, qb, sb);
    if (T > 5u) a5 += ie_rq_dot_sub(IE_RQ_IQ3_S, blk, xq + (unsigned long)5u * xs, nb, qb, sb);
    if (T > 6u) a6 += ie_rq_dot_sub(IE_RQ_IQ3_S, blk, xq + (unsigned long)6u * xs, nb, qb, sb);
    if (T > 7u) a7 += ie_rq_dot_sub(IE_RQ_IQ3_S, blk, xq + (unsigned long)7u * xs, nb, qb, sb);
  }
  const float v0 = T > 0u ? wave_tree_f(a0) : 0.0f;
  const float v1 = T > 1u ? wave_tree_f(a1) : 0.0f;
  const float v2 = T > 2u ? wave_tree_f(a2) : 0.0f;
  const float v3 = T > 3u ? wave_tree_f(a3) : 0.0f;
  const float v4 = T > 4u ? wave_tree_f(a4) : 0.0f;
  const float v5 = T > 5u ? wave_tree_f(a5) : 0.0f;
  const float v6 = T > 6u ? wave_tree_f(a6) : 0.0f;
  const float v7 = T > 7u ? wave_tree_f(a7) : 0.0f;
  if (l == 0u) {
    G float *y0 = (G float *)((G u8 *)y);
    if (T > 0u) ((G float *)((G u8 *)y0 + 0ul * ys))[r] = epilogue(v0, r, bias, res ? (const G float *)((const G u8 *)res + 0ul * rs) : res);
    if (T > 1u) ((G float *)((G u8 *)y0 + ys))[r] = epilogue(v1, r, bias, res ? (const G float *)((const G u8 *)res + rs) : res);
    if (T > 2u) ((G float *)((G u8 *)y0 + 2ul * ys))[r] = epilogue(v2, r, bias, res ? (const G float *)((const G u8 *)res + 2ul * rs) : res);
    if (T > 3u) ((G float *)((G u8 *)y0 + 3ul * ys))[r] = epilogue(v3, r, bias, res ? (const G float *)((const G u8 *)res + 3ul * rs) : res);
    if (T > 4u) ((G float *)((G u8 *)y0 + 4ul * ys))[r] = epilogue(v4, r, bias, res ? (const G float *)((const G u8 *)res + 4ul * rs) : res);
    if (T > 5u) ((G float *)((G u8 *)y0 + 5ul * ys))[r] = epilogue(v5, r, bias, res ? (const G float *)((const G u8 *)res + 5ul * rs) : res);
    if (T > 6u) ((G float *)((G u8 *)y0 + 6ul * ys))[r] = epilogue(v6, r, bias, res ? (const G float *)((const G u8 *)res + 6ul * rs) : res);
    if (T > 7u) ((G float *)((G u8 *)y0 + 7ul * ys))[r] = epilogue(v7, r, bias, res ? (const G float *)((const G u8 *)res + 7ul * rs) : res);
  }
}

#ifndef IE_MEGA /* Q2_0 runs as separate launches only: no megakernel set lists these */
/* Q2_0 (Ternary Bonsai: 64 weights in 18 bytes, codes -1/0/+1 times one f16 scale), read as raw 256-weight blocks of
 * four ggml blocks (72 bytes; tag IE_RQ_Q2_0, kernels/ie_iqraw.inc). The one-token and the 2-to-8-token kernels, with
 * the arguments, row map and sums of the other raw types (ie_gemv_raw_iq3s, ie_gemv_raw_iq3s_tr), so the two agree
 * bitwise. src/hip.c launches nothing else for this type (no _tr4/_tr8/_tr16/_t16, GEMM, fused or multi-matrix kernel). */
/* gemv_rawq_rows for Q2_0: the same row map, lane loop and wave sum, calling ie_rq_sub_q2_0 itself. The type switches
 * of ie_iqraw.inc have no Q2_0 case on the device (see ie_rq_bs), so the kernels that switch on a runtime type keep
 * their code. */
static inline void gemv_q2_0_rows(u32 g, const G u8 *q, const G u8 *xq, G float *y, u32 rows, u32 nb, const G float *bias,
                                  const G float *res) {
  const u32 wv = (u32)__builtin_amdgcn_readfirstlane(tid() >> 5);
  const u32 r = ie_gemv_row(g, wv), l = lane();
  if (r < rows) {
    const u32 mb = nb / 8u;
    const G u8 *row = rq_uniform(q + (unsigned long)r * mb * IE_RQ_Q2_0_BS);
    xq = rq_uniform(xq);
    float acc = 0.0f;
    for (u32 b = l; b < nb; b += 32u) acc += ie_rq_sub_q2_0(row, (b >> 3u) * IE_RQ_Q2_0_BS, xq, nb, b);
    acc = wave_tree_f(acc);
    if (l == 0u) y[r] = epilogue(acc, r, bias, res);
  }
}
KERNEL ie_gemv_raw_q2_0(const G u8 *q, const G u8 *xq, G float *y, u32 rows, u32 nb, u32 type,
                        const G float *bias, const G float *res, const G float *nw, G float *ny, G u8 *nq,
                        float eps, G u32 *count, u32 xs, u32 ys, u32 rs) {
  (void)type;
  const G u8 *x = TOKC(xq, xs);
  G float *yy = TOK(y, ys);
  const G float *rr = res ? (const G float *)((const G u8 *)res + (unsigned long)tokid() * rs) : res;
  gemv_q2_0_rows(wgid(), q, x, yy, rows, nb, bias, rr);
  if (nw) gemv_norm_tail(yy, rows, nw, ny, nq, eps, count);
}
KERNEL ie_gemv_raw_q2_0_tr(const G u8 *q, const G u8 *xq, G float *y, u32 rows, u32 nb, u32 T,
                           const G float *bias, const G float *res, const G float *nw, G float *ny, G u8 *nq,
                           float eps, G u32 *count, u32 xs, u32 ys, u32 rs) {
  (void)nw, (void)ny, (void)nq, (void)eps, (void)count; /* no fused norm */
  const u32 r = ie_gemv_row(wgid(), (u32)__builtin_amdgcn_readfirstlane(tid() >> 5)), l = lane();
  if (r >= rows || T == 0u) return;
  const u32 mb = nb / 8u, bs = IE_RQ_Q2_0_BS;
  const G u8 *row = q + (unsigned long)r * mb * bs;
  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
  for (u32 b = l; b < nb; b += 32u) { /* the row kernel's sub-block map: all 32 lanes busy */
    const G u8 *blk = row + (unsigned long)(b >> 3u) * bs;
    if (T > 0u) a0 += ie_rq_sub_q2_0(blk, 0u, xq, nb, b);
    if (T > 1u) a1 += ie_rq_sub_q2_0(blk, 0u, xq + (unsigned long)xs, nb, b);
    if (T > 2u) a2 += ie_rq_sub_q2_0(blk, 0u, xq + (unsigned long)2u * xs, nb, b);
    if (T > 3u) a3 += ie_rq_sub_q2_0(blk, 0u, xq + (unsigned long)3u * xs, nb, b);
    if (T > 4u) a4 += ie_rq_sub_q2_0(blk, 0u, xq + (unsigned long)4u * xs, nb, b);
    if (T > 5u) a5 += ie_rq_sub_q2_0(blk, 0u, xq + (unsigned long)5u * xs, nb, b);
    if (T > 6u) a6 += ie_rq_sub_q2_0(blk, 0u, xq + (unsigned long)6u * xs, nb, b);
    if (T > 7u) a7 += ie_rq_sub_q2_0(blk, 0u, xq + (unsigned long)7u * xs, nb, b);
  }
  const float v0 = T > 0u ? wave_tree_f(a0) : 0.0f;
  const float v1 = T > 1u ? wave_tree_f(a1) : 0.0f;
  const float v2 = T > 2u ? wave_tree_f(a2) : 0.0f;
  const float v3 = T > 3u ? wave_tree_f(a3) : 0.0f;
  const float v4 = T > 4u ? wave_tree_f(a4) : 0.0f;
  const float v5 = T > 5u ? wave_tree_f(a5) : 0.0f;
  const float v6 = T > 6u ? wave_tree_f(a6) : 0.0f;
  const float v7 = T > 7u ? wave_tree_f(a7) : 0.0f;
  if (l == 0u) {
    G float *y0 = (G float *)((G u8 *)y);
    if (T > 0u) ((G float *)((G u8 *)y0 + 0ul * ys))[r] = epilogue(v0, r, bias, res ? (const G float *)((const G u8 *)res + 0ul * rs) : res);
    if (T > 1u) ((G float *)((G u8 *)y0 + ys))[r] = epilogue(v1, r, bias, res ? (const G float *)((const G u8 *)res + rs) : res);
    if (T > 2u) ((G float *)((G u8 *)y0 + 2ul * ys))[r] = epilogue(v2, r, bias, res ? (const G float *)((const G u8 *)res + 2ul * rs) : res);
    if (T > 3u) ((G float *)((G u8 *)y0 + 3ul * ys))[r] = epilogue(v3, r, bias, res ? (const G float *)((const G u8 *)res + 3ul * rs) : res);
    if (T > 4u) ((G float *)((G u8 *)y0 + 4ul * ys))[r] = epilogue(v4, r, bias, res ? (const G float *)((const G u8 *)res + 4ul * rs) : res);
    if (T > 5u) ((G float *)((G u8 *)y0 + 5ul * ys))[r] = epilogue(v5, r, bias, res ? (const G float *)((const G u8 *)res + 5ul * rs) : res);
    if (T > 6u) ((G float *)((G u8 *)y0 + 6ul * ys))[r] = epilogue(v6, r, bias, res ? (const G float *)((const G u8 *)res + 6ul * rs) : res);
    if (T > 7u) ((G float *)((G u8 *)y0 + 7ul * ys))[r] = epilogue(v7, r, bias, res ? (const G float *)((const G u8 *)res + 7ul * rs) : res);
  }
}
#endif

#ifndef IE_MEGA /* OP_HADQ runs as a separate launch only: no megakernel set lists it */
/* ie_hadq_src of core/ie_hadq.h: the input element that element i reads under the tiled -> grouped head order of the
 * Gated DeltaNet output (nk key heads, rep value heads per key head, hd values per head; nk == 0: i itself). */
static inline u32 hadq_src(u32 i, u32 nk, u32 rep, u32 hd) {
  if (!nk) return i;
  const u32 d = i % hd, g = i / hd;
  return ((g % rep) * nk + g / rep) * hd + d;
}
/* OP_HADQ (src/model.h): the Q8 input of a Hadamard-folded matrix (Ternary Bonsai), y = H (D (P x)) quantized as
 * ie_quant_q8 quantizes, with the float operations of the host model core/ie_hadq.h in its order, so the record is
 * the one cpu_quant_q8 writes from ie_hadq_f32. Workgroup g of token tokid() (grid y, byte strides xs and qs) does
 * Hadamard block g: the hbs consecutive elements from g hbs (hbs a power of two, 32 .. 4096, held in hq_y):
 *  1. element j of the block = x[hadq_src(g hbs + j)] * s[g hbs + j], an exact multiply by +-1, into LDS;
 *  2. the butterfly stages h = 1, 2, .., hbs / 2: pair p < hbs / 2 is (j, j + h) with
 *     j = ((p & ~(h - 1)) << 1) | (p & (h - 1)), so the pairs of the stage are those with (j & h) == 0, each once
 *     (any thread order gives the same values); (u, v) becomes (u + v, u - v), one rounding each; a barrier ends
 *     every stage;
 *  3. wave w quantizes sub-blocks w, w + 8, .. of 32 elements with quant_wave, each element first multiplied by
 *     scale (the host's last step), into Q8 block g hbs / 32 + sub-block of the record of the n-element vector. */
static LDS float hq_y[4096];
KERNEL ie_hadq(const G float *x, const G float *s, G u8 *q, u32 n, u32 hbs, float scale, u32 nk, u32 rep, u32 hd,
               u32 xs, u32 qs) {
#pragma clang fp contract(off)
  x = TOKC(x, xs), q = TOK(q, qs);
  const u32 b0 = wgid() * hbs;
  for (u32 j = tid(); j < hbs; j += NT) hq_y[j] = x[hadq_src(b0 + j, nk, rep, hd)] * s[b0 + j];
  lbarrier();
  for (u32 h = 1u; h < hbs; h <<= 1) {
    for (u32 p = tid(); p < (hbs >> 1); p += NT) {
      const u32 j = ((p & ~(h - 1u)) << 1) | (p & (h - 1u));
      const float u = hq_y[j], v = hq_y[j + h];
      hq_y[j] = u + v;
      hq_y[j + h] = u - v;
    }
    lbarrier();
  }
  const u32 nb = n >> 5, sb = hbs >> 5;
  for (u32 k = tid() >> 5; k < sb; k += 8u) quant_wave(hq_y[k * 32u + lane()] * scale, wgid() * sb + k, q, nb);
}
#endif

#ifndef IE_MEGA /* not in the megakernel (its sets list the _tr kernels; src/hip.c keeps those for megakernel runs) */
#ifndef IE_RQ_Q8_0
#define IE_RQ_Q8_0 8u
#endif
static inline __attribute__((always_inline)) void gemv_q8q8_mseg(u32 wg, const G u8 *q, const G u8 *xq, G float *y,
                                                                 u32 rows, u32 nb, u32 T, const G float *bias,
                                                                 const G float *res, u32 xs, u32 ys, u32 rs) {
  const u32 gr = ie_gemv_ngroups(rows), t = wg / gr, g = wg - t * gr;
  if (t >= T) return;
  gemv_q8q8_rows(g, (const G u32 *)bias, (const G f16 *)q, xq + (unsigned long)t * xs,
                 (G float *)((G u8 *)y + (unsigned long)t * ys), rows, nb, (const G float *)0,
                 res ? (const G float *)((const G u8 *)res + (unsigned long)t * rs) : (const G float *)0);
}
#include "ie_raw_tr4.inc"
/* Verify of a longer speculative step: 5 to 9 tokens through one pass over the weights (ie_gemv_raw_*_tr8).
 *
 * The same idea as the _tr4 kernels: the token count is a compile-time constant in each case of the switch, and a
 * wave may do two rows that share the activation loads of the tokens. Same sums as ie_gemv_raw_*_tr (each token's
 * lane adds the sub-blocks l, l + 32, ... in ascending order, then the wave tree), so every output is bitwise equal.
 * IE_TR8_Rn is the number of rows per wave at n tokens (1, 2 or 4; src/hip.c tr8_rpw must agree: the grid is
 * rows / (8 R) workgroups). IE_TR8_GRP > 0 and < n works through the tokens in groups of that many, with a
 * scheduling barrier between the groups, so that the activation registers of all tokens are not live at once. */
#ifndef IE_TR8_R5
#define IE_TR8_R5 2u
#endif
#ifndef IE_TR8_R6
#define IE_TR8_R6 2u
#endif
#ifndef IE_TR8_R7
#define IE_TR8_R7 2u /* 2 rows: 7 to 31% faster than 1 at 7 tokens, 9 to 27% at 8 (tools/raw_gemv_bench.py -tr8) */
#endif
#ifndef IE_TR8_R8
#define IE_TR8_R8 2u
#endif
#ifndef IE_TR8_R9 /* 9 tokens: a verify of 8 drafts */
#define IE_TR8_R9 2u
#endif
#ifndef IE_TR8_GRP
#define IE_TR8_GRP 8u
#endif
/* the token group at 9 tokens (IE_TR8_GRP9; 9: one group, the weights decoded once for all 9) */
#ifndef IE_TR8_GRP9
#define IE_TR8_GRP9 9u
#endif
#ifndef IE_TR16_R
#define IE_TR16_R 2u
#endif
#define TR8_GRPN(n) ((n) > 9u ? 8u : (n) > 8u ? IE_TR8_GRP9 : IE_TR8_GRP)
/* 4 rows per wave for the types that were faster so at 8 tokens (IQ1_S, IQ1_M: their activations are a larger share
 * of the work per weight byte); IE_TR8_R8X=0: IE_TR8_R8 for every type. src/hip.c tr8_rpw must agree. */
#ifndef IE_TR8_R8X
#define IE_TR8_R8X 1
#endif
#define TR8_R8(type) (IE_TR8_R8X && ((type) == IE_RQ_IQ1_S || (type) == IE_RQ_IQ1_M) ? 4u : IE_TR8_R8)
/* The other IQ grids from LDS too (IE_TR8_LDS=0: from global memory): the lookups have a different address in every
 * lane, which LDS serves far faster than the vector cache. Each kernel copies only its own type's tables.
 * The kernel of several matrices (ie_gemv_raw_tr8_m, mt = 1) keeps the tables of whichever type a workgroup has in
 * one array, tr8_tab: the sign masks at 0 .. 127, the grid from TR8_TG on (2048 entries: IQ1_S / IQ1_M, the largest;
 * the IQ3 grids are 32-bit). */
#ifndef IE_TR8_LDS
#define IE_TR8_LDS 1
#endif
#ifndef LDSP
#define LDSP __attribute__((address_space(3)))
#endif
#define TR8_TG 128u
LDS static ie_rq_u64 tr8_tab[TR8_TG + 2048u];
/* The IQ2 grids (IQ2_XXS, IQ2_XS, IQ2_S: every byte 8, 25 or 43) as codes 0, 1, 2 in LDS (IE_TR8_PERM, default 1):
 * one byte permute turns a code with the weight's sign at bit 2 into the signed byte (selector c: 8, 25, 43 from the
 * low word; c + 4: -8, -25, -43 from the high one), so a signed word is an and-or and a permute where it was an xor,
 * an and and an add (IQ2_S: its byte masks, 4 more instructions per word, are not built at all). The same int8
 * values, so bitwise the same sums. */
#ifndef IE_TR8_PERM
#define IE_TR8_PERM 1
#endif
#if IE_TR8_PERM
#if !IE_TR8_LDS
#error IE_TR8_PERM needs IE_TR8_LDS
#endif
#define TR8_P2(sel) __builtin_amdgcn_perm(0x00D5E7F8u, 0x002B1908u, (sel))
/* the code word of a grid entry: byte b -> (b > 8) + (b > 25) */
static inline __attribute__((always_inline)) ie_rq_u64 tr8_code8(ie_rq_u64 g) {
  ie_rq_u64 c = 0u;
  for (ie_rq_u32 i = 0; i < 8u; i++) {
    const ie_rq_u32 b = (ie_rq_u32)(g >> (8u * i)) & 255u;
    c |= (ie_rq_u64)((b > 8u ? 1u : 0u) + (b > 25u ? 1u : 0u)) << (8u * i);
  }
  return c;
}
/* the signed word of 4 codes c and a sign mask m (0x00 / 0xff bytes), or of 4 sign bits b (bit i: weight i;
 * b * 0x00810204 holds bit i at bit 2 of byte i with no carries, as ie_rq_mask4) */
#define TR8_SGN_M(c, m) TR8_P2(((m) & 0x04040404u) | (c))
#define TR8_SGN_B(c, b) TR8_P2((((b) * 0x00810204u) & 0x04040404u) | (c))
#define TR8_G2C(g) tr8_code8(g)
/* IE_TR8_KSALU: the IQ2_XXS / IQ2_XS sign masks from their 7-bit index s (ie_rq_ksigns64: bit 7 = the parity of s)
 * without their LDS table: one LDS load per group of 8 instead of two. p = s * 0x00810204 holds s at bits 2, 9, 16, 23
 * (7 bits apart, s < 128: no carries), so bit 2 of byte i of p is bit i of s (weights 0-3) and of p >> 4 bit i + 4
 * (weights 4-6); byte 3 of the high word takes the parity (popcount bit 0 at bit 26; its higher bits fall outside the
 * mask). These kernels are about as limited by their LDS loads as by their ALU: this removes half the loads for 3
 * more instructions per group. */
#ifndef IE_TR8_KSALU
#define IE_TR8_KSALU 0
#endif
#define TR8_KSW(c0, c1, s, lo, hi)                                                                       \
  do {                                                                                                   \
    const ie_rq_u32 p_ = (s) * 0x00810204u;                                                              \
    (lo) = TR8_P2((p_ & 0x04040404u) | (c0));                                                            \
    (hi) = TR8_P2((((ie_rq_u32)__builtin_popcount(s) << 26u | (p_ >> 4u)) & 0x04040404u) | (c1));        \
  } while (0)
#else
#define TR8_G2C(g) (g)
#endif
#define TR8_TAB32(i) ((LDSP ie_rq_u32 *)(tr8_tab + TR8_TG))[(i)]
#define TR8_GRID_XXS(i) (mt ? tr8_tab[TR8_TG + (i)] : tr4_xxs_grid[(i)])
#define TR8_KS(i) (mt ? tr8_tab[(i)] : tr4_ks[(i)])
/* IQ1_M in _tr8 / _tr8_m: each group of 8 weights as 8 g +- 1 folded via v_perm_b32 on ie_rq_iq1s_grid (16 KiB LDS),
 * so a token's dot is 2 dot4 per group, without the activations' sum and without a 32 KiB tr8_g1m table (bitwise
 * identical outputs). IE_TR8_IQ1M_FOLD=0: the grid and the sum. */
#ifndef IE_TR8_IQ1M_FOLD
#define IE_TR8_IQ1M_FOLD 1
#endif
#if IE_TR8_LDS
LDS static ie_rq_u64 tr8_g2xs[512], tr8_g2s[1024], tr8_g1s[2048];
LDS static ie_rq_u32 tr8_g3xxs[256], tr8_g3s[512];
#define TR8_G2XS(i) (mt ? tr8_tab[TR8_TG + (i)] : tr8_g2xs[(i)])
#define TR8_G2S(i) (mt ? tr8_tab[TR8_TG + (i)] : tr8_g2s[(i)])
#define TR8_G1S(i) (mt ? tr8_tab[TR8_TG + (i)] : tr8_g1s[(i)])
#define TR8_G3XXS(i) (mt ? TR8_TAB32(i) : tr8_g3xxs[(i)])
#define TR8_G3S(i) (mt ? TR8_TAB32(i) : tr8_g3s[(i)])
#define TR8_KSG(i) (mt ? tr8_tab[(i)] : tr4_ks[(i)])
#else
#define TR8_G2XS(i) (mt ? tr8_tab[TR8_TG + (i)] : ie_rq_iq2xs_grid[(i)])
#define TR8_G2S(i) (mt ? tr8_tab[TR8_TG + (i)] : ie_rq_iq2s_grid[(i)])
#define TR8_G1S(i) (mt ? tr8_tab[TR8_TG + (i)] : ie_rq_iq1s_grid[(i)])
#define TR8_G3XXS(i) (mt ? TR8_TAB32(i) : ie_rq_iq3xxs_grid[(i)])
#define TR8_G3S(i) (mt ? TR8_TAB32(i) : ie_rq_iq3s_grid[(i)])
#define TR8_KSG(i) (mt ? tr8_tab[(i)] : ie_rq_ksigns64[(i)])
#endif
/* The contribution of sub-block b (32 weights) of one token to a lane's sum: ie_rq_dot_sub (kernels/ie_iqraw.inc) with
 * the same sums, written so that the activation loads are a wave-uniform base (xb, the token's buffer) plus a 32-bit
 * lane offset: every load of every token then reads the same three lane offsets, and the compiler does not build one
 * 64-bit vector address per token and per load. p is the raw 256-weight block of the row that holds sub-block b. The
 * IQ2_XXS tables come from LDS (TR8_GRID_XXS, TR8_KS). IE_TR8_KEEPZERO: add the term to a 0.0f first, as the original
 * does; without it the term is returned as it is (the lane sums start at +0.0f, so a term of -0.0f added to one or to
 * 0.0f + the term makes the same sum). */
/* sx (the _tr9 kernels: b the same in every lane): the activations through a constant-memory pointer, which lets the
 * compiler use scalar loads for them (it cannot prove that a global pointer's memory is not written) */
#define TR8_CSP __attribute__((address_space(4)))
#define TR8_LD(T, a) (sx ? *(const TR8_CSP T *)(a) : *(const G T *)(a))
#define TR8_X(w) TR8_LD(ie_rq_u32, xb + xo + 4u * (w))
static inline __attribute__((always_inline)) float tr8_dot(const ie_rq_u32 type, const int mt, IE_RQP *p, IE_RQP *xb, ie_rq_u32 nb,
                                                           ie_rq_u32 b, const int sx) {
#pragma clang fp contract(off)
  const ie_rq_u32 s = b & 7u, xo = 32u * b;
  const float dav = TR8_LD(float, xb + (32u * nb + 4u * b)); /* the scale of this 32-block of the token */
  float acc = 0.0f;
#ifdef IE_TR8_KEEPZERO
#define TR8_RET(term) do { acc += (term); return acc; } while (0)
#else
#define TR8_RET(term) return (term)
#endif
  switch (type) {
    case IE_RQ_Q2_K: {
      IE_RQP *ps = p + 2u * s, *pq = p + (16u + (s >> 2u) * 32u);
      const float d = ie_rq_h2f(ie_rq_a16(p, 80u)), mn = ie_rq_h2f(ie_rq_a16(p, 82u));
      const ie_rq_u32 sc16 = ie_rq_a16(ps, 0u);
      const ie_rq_u32 sh = 2u * (s & 3u), qmask = 0x03030303u << sh;
      for (ie_rq_u32 h = 0; h < 2u; h++) {
        const ie_rq_u32 sc = (sc16 >> (8u * h)) & 255u;
        ie_rq_u32 idots = 0u;
        for (ie_rq_u32 w = 0; w < 4u; w++) idots = ie_dot4_us(idots, ie_rq_a32(pq, 16u * h + 4u * w) & qmask, TR8_X(4u * h + w));
        const ie_rq_u32 idot = (ie_rq_u32)((int)idots >> sh);
        const float dw = d * (float)(sc & 15u), dm = mn * (float)(sc >> 4u);
        const ie_rq_u32 xs = ie_dot4_ss(ie_dot4_ss(0u, TR8_X(4u * h), 0x01010101u), TR8_X(4u * h + 1u), 0x01010101u) +
                             ie_dot4_ss(ie_dot4_ss(0u, TR8_X(4u * h + 2u), 0x01010101u), TR8_X(4u * h + 3u), 0x01010101u);
        const float term = dav * (dw * (float)(int)idot - dm * (float)(int)xs);
#ifdef IE_TR8_KEEPZERO
        acc += term;
#else
        acc = h == 0u ? term : acc + term;
#endif
      }
      return acc;
    }
    case IE_RQ_IQ2_XXS: {
      const ie_rq_u32 o = 2u + 8u * s;
      const float d = ie_rq_h2f(ie_rq_a16(p, 0u));
      const ie_rq_u32 a0 = ie_rq_a32(p, o), a1 = ie_rq_a32(p, o + 4u);
      const float dw = d * (0.5f + (float)(a1 >> 28u)) * 0.25f;
      ie_rq_u32 idot = 0u;
      for (ie_rq_u32 l = 0; l < 4u; l++) {
#if IE_TR8_PERM && IE_TR8_KSALU
        {
          const ie_rq_u64 g = TR8_GRID_XXS(ie_byte(a0, l));
          ie_rq_u32 wl, wh;
          TR8_KSW((ie_rq_u32)g, (ie_rq_u32)(g >> 32u), (a1 >> (7u * l)) & 127u, wl, wh);
          idot = ie_dot4_ss(ie_dot4_ss(idot, wl, TR8_X(2u * l)), wh, TR8_X(2u * l + 1u));
          continue;
        }
#endif
        const ie_rq_u64 m = TR8_KS((a1 >> (7u * l)) & 127u), g = TR8_GRID_XXS(ie_byte(a0, l));
#if IE_TR8_PERM
        idot = ie_dot4_ss(ie_dot4_ss(idot, TR8_SGN_M((ie_rq_u32)g, (ie_rq_u32)m), TR8_X(2u * l)),
                          TR8_SGN_M((ie_rq_u32)(g >> 32u), (ie_rq_u32)(m >> 32u)), TR8_X(2u * l + 1u));
#else
        idot = ie_dot4_ss(ie_dot4_ss(idot, ie_rq_ssign((ie_rq_u32)g, (ie_rq_u32)m), TR8_X(2u * l)),
                          ie_rq_ssign((ie_rq_u32)(g >> 32u), (ie_rq_u32)(m >> 32u)), TR8_X(2u * l + 1u));
#endif
      }
      TR8_RET(dav * (dw * (float)(int)idot));
    }
    case IE_RQ_IQ2_XS: {
      const float d = ie_rq_h2f(ie_rq_a16(p, 0u));
      const ie_rq_u32 sc = (ie_rq_a16(p, 66u + 2u * (s >> 1u)) >> (8u * (s & 1u))) & 255u;
      const float dw0 = d * (0.5f + (float)(sc & 15u)) * 0.25f, dw1 = d * (0.5f + (float)(sc >> 4u)) * 0.25f;
      ie_rq_u32 id0 = 0u, id1 = 0u;
      for (ie_rq_u32 l = 0; l < 4u; l++) {
        const ie_rq_u32 q2 = ie_rq_a16(p, 2u + 8u * s + 2u * l);
#if IE_TR8_PERM && IE_TR8_KSALU
        {
          const ie_rq_u64 g = TR8_G2XS(q2 & 511u);
          ie_rq_u32 wl, wh;
          TR8_KSW((ie_rq_u32)g, (ie_rq_u32)(g >> 32u), q2 >> 9u, wl, wh);
          const ie_rq_u32 id = ie_dot4_ss(ie_dot4_ss(0u, wl, TR8_X(2u * l)), wh, TR8_X(2u * l + 1u));
          if (l < 2u) id0 += id; else id1 += id;
          continue;
        }
#endif
        const ie_rq_u64 m = TR8_KSG(q2 >> 9u), g = TR8_G2XS(q2 & 511u);
#if IE_TR8_PERM
        const ie_rq_u32 id = ie_dot4_ss(ie_dot4_ss(0u, TR8_SGN_M((ie_rq_u32)g, (ie_rq_u32)m), TR8_X(2u * l)),
                                        TR8_SGN_M((ie_rq_u32)(g >> 32u), (ie_rq_u32)(m >> 32u)), TR8_X(2u * l + 1u));
#else
        const ie_rq_u32 id = ie_dot4_ss(ie_dot4_ss(0u, ie_rq_ssign((ie_rq_u32)g, (ie_rq_u32)m), TR8_X(2u * l)),
                                        ie_rq_ssign((ie_rq_u32)(g >> 32u), (ie_rq_u32)(m >> 32u)), TR8_X(2u * l + 1u));
#endif
        if (l < 2u) id0 += id; else id1 += id;
      }
      TR8_RET(dav * (dw0 * (float)(int)id0 + dw1 * (float)(int)id1));
    }
    case IE_RQ_IQ2_S: {
      const float d = ie_rq_h2f(ie_rq_a16(p, 0u));
      const ie_rq_u32 qh = (ie_rq_a16(p, 66u + 2u * (s >> 1u)) >> (8u * (s & 1u))) & 255u;
      const ie_rq_u32 sc = (ie_rq_a16(p, 74u + 2u * (s >> 1u)) >> (8u * (s & 1u))) & 255u;
      const ie_rq_u32 qlo = ie_rq_a32(p, 2u + 4u * s), sgn = ie_rq_a32(p, 34u + 4u * s);
      const float dw0 = d * (0.5f + (float)(sc & 15u)) * 0.25f, dw1 = d * (0.5f + (float)(sc >> 4u)) * 0.25f;
      ie_rq_u32 id0 = 0u, id1 = 0u;
      for (ie_rq_u32 l = 0; l < 4u; l++) {
        const ie_rq_u32 idx = ie_byte(qlo, l) | ((qh << (8u - 2u * l)) & 0x300u);
#if IE_TR8_PERM
        const ie_rq_u32 sb = ie_byte(sgn, l);
        const ie_rq_u64 g = TR8_G2S(idx);
        const ie_rq_u32 id = ie_dot4_ss(ie_dot4_ss(0u, TR8_SGN_B((ie_rq_u32)g, sb & 15u), TR8_X(2u * l)),
                                        TR8_SGN_B((ie_rq_u32)(g >> 32u), sb >> 4u), TR8_X(2u * l + 1u));
#else
        const ie_rq_u64 m = ie_rq_mask8(ie_byte(sgn, l)), g = TR8_G2S(idx);
        const ie_rq_u32 id = ie_dot4_ss(ie_dot4_ss(0u, ie_rq_ssign((ie_rq_u32)g, (ie_rq_u32)m), TR8_X(2u * l)),
                                        ie_rq_ssign((ie_rq_u32)(g >> 32u), (ie_rq_u32)(m >> 32u)), TR8_X(2u * l + 1u));
#endif
        if (l < 2u) id0 += id; else id1 += id;
      }
      TR8_RET(dav * (dw0 * (float)(int)id0 + dw1 * (float)(int)id1));
    }
    case IE_RQ_IQ3_XXS: {
      const float d = ie_rq_h2f(ie_rq_a16(p, 0u));
      const ie_rq_u32 aux = ie_rq_a32(p, 66u + 4u * s);
      const float dw = d * (0.5f + (float)(aux >> 28u)) * 0.5f;
      ie_rq_u32 idot = 0u;
      for (ie_rq_u32 l = 0; l < 4u; l++) {
        const ie_rq_u32 qp = ie_rq_a16(p, 2u + 8u * s + 2u * l);
        const ie_rq_u32 g1 = TR8_G3XXS(qp & 255u);
        const ie_rq_u32 g2 = TR8_G3XXS(qp >> 8u);
        const ie_rq_u64 m = TR8_KSG((aux >> (7u * l)) & 127u);
        idot = ie_dot4_ss(ie_dot4_ss(idot, ie_rq_ssign(g1, (ie_rq_u32)m), TR8_X(2u * l)),
                          ie_rq_ssign(g2, (ie_rq_u32)(m >> 32u)), TR8_X(2u * l + 1u));
      }
      TR8_RET(dav * (dw * (float)(int)idot));
    }
    case IE_RQ_IQ3_S: {
      const float d = ie_rq_h2f(ie_rq_a16(p, 0u));
      const ie_rq_u32 qh = (ie_rq_a16(p, 66u + 2u * (s >> 1u)) >> (8u * (s & 1u))) & 255u;
      const ie_rq_u32 sc = (ie_rq_a16(p, 106u + 2u * (s >> 2u)) >> (4u * (s & 3u))) & 15u;
      const ie_rq_u32 sgn = ie_rq_a32(p, 74u + 4u * s);
      const float dw = d * (float)(int)(1u + 2u * sc);
      ie_rq_u32 idot = 0u;
      for (ie_rq_u32 l = 0; l < 4u; l++) {
        const ie_rq_u32 qp = ie_rq_a16(p, 2u + 8u * s + 2u * l);
        const ie_rq_u32 i1 = (qp & 255u) | (((qh >> (2u * l)) & 1u) << 8u);
        const ie_rq_u32 i2 = (qp >> 8u) | (((qh >> (2u * l + 1u)) & 1u) << 8u);
        const ie_rq_u32 g1 = TR8_G3S(i1), g2 = TR8_G3S(i2);
        const ie_rq_u64 m = ie_rq_mask8(ie_byte(sgn, l));
        idot = ie_dot4_ss(ie_dot4_ss(idot, ie_rq_ssign(g1, (ie_rq_u32)m), TR8_X(2u * l)),
                          ie_rq_ssign(g2, (ie_rq_u32)(m >> 32u)), TR8_X(2u * l + 1u));
      }
      TR8_RET(dav * (dw * (float)(int)idot));
    }
    case IE_RQ_IQ1_S: {
      IE_RQP *pi = p + 4u * s, *ph = p + 2u * s;
      const float d = ie_rq_h2f(ie_rq_a16(p, 0u));
      const ie_rq_u32 qh = ie_rq_a16(ph, 34u), qlo = ie_rq_a32(pi, 2u);
      const float dw = d * (float)(int)(2u * ((qh >> 12u) & 7u) + 1u);
      /* the folded 8 g +- 1 table (as IQ1_M) gives bitwise the same sums but was no faster here (375 GB/s both, 6
       * tokens): this type's time is its grid lookups, not the arithmetic */
      const float del = (qh & 0x8000u) != 0u ? -0.125f : 0.125f; /* IQ1S_DELTA */
      ie_rq_u32 idot = 0u;
      for (ie_rq_u32 l = 0; l < 4u; l++) {
        const ie_rq_u32 idx = ie_byte(qlo, l) | (((qh >> (3u * l)) & 7u) << 8u);
        const ie_rq_u64 g = TR8_G1S(idx);
        idot = ie_dot4_ss(ie_dot4_ss(idot, (ie_rq_u32)g, TR8_X(2u * l)), (ie_rq_u32)(g >> 32u), TR8_X(2u * l + 1u));
      }
      const ie_rq_u32 as = TR8_LD(ie_rq_u32, xb + (36u * nb + 4u * b)); /* the int8 sum of this 32-block */
      TR8_RET(dav * (dw * ((float)(int)idot + del * (float)(int)as)));
    }
    case IE_RQ_IQ1_M: {
      IE_RQP *pi = p + 4u * s, *ph = p + 2u * s;
      const ie_rq_u32 slo = ie_rq_a32(p, 48u), shi = ie_rq_a32(p, 52u);
      const ie_rq_u32 s0 = slo & 0xFFFFu, s1 = slo >> 16u, s2 = shi & 0xFFFFu, s3 = shi >> 16u;
      const float d = ie_rq_h2f((s0 >> 12u) | ((s1 >> 8u) & 0x00F0u) | ((s2 >> 4u) & 0x0F00u) | (s3 & 0xF000u));
      const ie_rq_u32 pair = (s & 4u) != 0u ? shi : slo;
      const ie_rq_u32 scv = pair >> (16u * ((s >> 1u) & 1u)), qhb = ie_rq_a16(ph, 32u), qlo = ie_rq_a32(pi, 0u), sh = 6u * (s & 1u);
      const float dq0 = (d * (float)(int)(2u * ((scv >> sh) & 7u) + 1u)) * 0.125f;
      const float dq1 = (d * (float)(int)(2u * ((scv >> (sh + 3u)) & 7u) + 1u)) * 0.125f;
#if IE_TR8_IQ1M_FOLD
      ie_rq_u32 c0 = 0u, c1 = 0u;
      for (ie_rq_u32 l = 0; l < 4u; l++) {
        const ie_rq_u32 qh = l < 2u ? (qhb & 255u) : (qhb >> 8u);
        const ie_rq_u32 idx = ie_byte(qlo, l) | ((qh << (8u - 4u * (l & 1u))) & 0x700u);
        const ie_rq_u64 g = TR8_G1S(idx);
        const ie_rq_u32 tbl = (qh & ((l & 1u) != 0u ? 0x80u : 0x08u)) != 0u ? 0xF70007FFu : 0xF9000901u;
        const ie_rq_u32 wl = __builtin_amdgcn_perm(0u, tbl, (ie_rq_u32)g & 0x03030303u);
        const ie_rq_u32 wh = __builtin_amdgcn_perm(0u, tbl, (ie_rq_u32)(g >> 32u) & 0x03030303u);
        const ie_rq_u32 xl = TR8_X(2u * l), xh = TR8_X(2u * l + 1u);
        if (l < 2u) c0 = ie_dot4_ss(ie_dot4_ss(c0, wl, xl), wh, xh);
        else c1 = ie_dot4_ss(ie_dot4_ss(c1, wl, xl), wh, xh);
      }
      TR8_RET(dav * (dq0 * (float)(int)c0 + dq1 * (float)(int)c1));
#else
      int t0 = 0, t1 = 0;
      for (ie_rq_u32 l = 0; l < 4u; l++) {
        const ie_rq_u32 qh = l < 2u ? (qhb & 255u) : (qhb >> 8u);
        const ie_rq_u32 idx = ie_byte(qlo, l) | ((qh << (8u - 4u * (l & 1u))) & 0x700u);
        const ie_rq_u64 g = TR8_G1S(idx);
        const ie_rq_u32 xl = TR8_X(2u * l), xh = TR8_X(2u * l + 1u);
        const ie_rq_u32 id = ie_dot4_ss(ie_dot4_ss(0u, (ie_rq_u32)g, xl), (ie_rq_u32)(g >> 32u), xh);
        /* the delta term: the 8 activations' sum, or its negative when the row's sign bit is set; neither depends on
         * the row, so the rows of a wave share both and each row only selects */
        const ie_rq_u32 s8 = ie_dot4_ss(ie_dot4_ss(0u, 0x01010101u, xl), 0x01010101u, xh);
        const ie_rq_u32 n8 = 0u - s8; /* the dot with bytes of -1: the same int, without two more dots */
        const ie_rq_u32 dl = (qh & ((l & 1u) != 0u ? 0x80u : 0x08u)) != 0u ? n8 : s8;
        const int tg = (int)((id << 3u) + dl);
        if (l < 2u) t0 += tg; else t1 += tg;
      }
      TR8_RET(dav * (dq0 * (float)t0 + dq1 * (float)t1));
#endif
    }
    default: return 0.0f;
  }
}
#undef TR8_RET
#undef TR8_X
/* A pointer that is the same in every lane, said so (readfirstlane of both halves): the compiler then keeps it in
 * scalar registers and every load is that base plus one 32-bit lane offset, instead of chains of 64-bit vector adds
 * (one per token) in each trip of the loop. The builtin returns a signed int: each half goes into a u32 before it is
 * widened, or a low half with bit 31 set would fill the high half with ones. */
static inline __attribute__((always_inline)) const G u8 *tr8_uniform(const G u8 *p) {
  const unsigned long v = (unsigned long)p;
  const u32 lo = (u32)__builtin_amdgcn_readfirstlane((u32)v), hi = (u32)__builtin_amdgcn_readfirstlane((u32)(v >> 32u));
  return (const G u8 *)(((unsigned long)hi << 32u) | (unsigned long)lo);
}
static inline __attribute__((always_inline)) void gemv_raw_tr8_run(const u32 type, const int mt, const u32 NTOK, const u32 R, u32 wg,
                                                                   const G u8 *q, const G u8 *xq, G float *y, u32 rows, u32 nb,
                                                                   u32 xs, u32 ys, u32 rs, const G float *bias, const G float *res) {
  const u32 wv = (u32)__builtin_amdgcn_readfirstlane(tid() >> 5); /* the wave's number in the workgroup, said to be the same in every lane */
  const u32 r0 = ie_gemv_row(wg, wv) * R, l = lane();
  if (r0 >= rows) return;
  const u32 mb = nb / 8u, bs = ie_rq_bs(type);
  const G u8 *row[4];
  _Pragma("unroll") for (u32 k = 0; k < R; k++) row[k] = tr8_uniform(q + (unsigned long)(r0 + k < rows ? r0 + k : r0) * mb * bs); /* past the last row: repeat the first */
  const G u8 *xt[16];
  _Pragma("unroll") for (u32 t = 0; t < NTOK; t++) xt[t] = tr8_uniform(xq + (unsigned long)t * xs);
  float a[4][16];
  _Pragma("unroll") for (u32 k = 0; k < R; k++)
    _Pragma("unroll") for (u32 t = 0; t < NTOK; t++) a[k][t] = 0.0f;
#ifdef IE_DBG_EXTRAX /* debug: IE_DBG_EXTRAX more 16-byte activation loads per trip (cache hits, one xor each) */
  u32 dbgx = 0u;
#endif
  for (u32 b = l; b < nb; b += 32u) { /* the row kernel's sub-block map: all 32 lanes busy */
    const u32 qb = b >> 3u;
#ifdef IE_DBG_EXTRAX
    _Pragma("unroll") for (u32 e = 0; e < IE_DBG_EXTRAX; e++) {
      const u32 bn = b + 1u + e / NTOK < nb ? b + 1u + e / NTOK : b - 1u - e / NTOK;
      const u32x4 v = *(const G u32x4 *)(xt[e % NTOK] + 32u * bn + 16u * ((e / NTOK) & 1u));
      dbgx ^= v.x ^ v.w;
    }
#endif
    _Pragma("unroll") for (u32 g0 = 0; g0 < NTOK; g0 += TR8_GRPN(NTOK)) {
      _Pragma("unroll") for (u32 k = 0; k < R; k++) {
        const G u8 *blk = row[k] + (unsigned long)qb * bs;
        _Pragma("unroll") for (u32 t = g0; t < g0 + TR8_GRPN(NTOK) && t < NTOK; t++)
            a[k][t] += tr8_dot(type, mt, blk, xt[t], nb, b, 0);
      }
      if (TR8_GRPN(NTOK) < NTOK) __builtin_amdgcn_sched_barrier(0);
    }
  }
  /* Lane t (< NTOK) finishes token t with the sums of lane 0 (readlane), the same epilogue: the residual loads of
   * all rows and tokens are in flight together, where lane 0 alone waited for each before the next store. */
  float o[4];
  _Pragma("unroll") for (u32 k = 0; k < R; k++) {
    o[k] = 0.0f;
    _Pragma("unroll") for (u32 t = 0; t < NTOK; t++) {
      const float s = I2F(__builtin_amdgcn_readlane(F2I(wave_tree_f(a[k][t])), 0));
      if (l == t) o[k] = s;
    }
  }
#ifdef IE_DBG_EXTRAX
  if (dbgx == 0x9E3779B1u) o[0] = 0.0f;
#endif
  if (l < NTOK) {
    const G float *rt = res ? (const G float *)((const G u8 *)res + (unsigned long)l * rs) : res;
    G float *yt = (G float *)((G u8 *)y + (unsigned long)l * ys);
    _Pragma("unroll") for (u32 k = 0; k < R; k++)
      if (bias && r0 + k < rows) o[k] = o[k] + bias[r0 + k];
    _Pragma("unroll") for (u32 k = 0; k < R; k++)
      if (rt && r0 + k < rows) o[k] = rt[r0 + k] + o[k];
    _Pragma("unroll") for (u32 k = 0; k < R; k++)
      if (r0 + k < rows) yt[r0 + k] = o[k];
  }
}
/* ie_gemv_raw_<type>_tr9: the same sums with one row per lane. Workgroup wg = rows 32 wg .. 32 wg + 31 (lane l: row
 * 32 wg + l); wave w does the sub-blocks b of the _tr8 lanes v = w, w + 8, w + 16, w + 24 (b = v, v + 32, ...), in
 * the same order, so each (row, token) gets the same 32 lane sums p_v. Every lane of a wave works on the same
 * sub-block, so the activations are the same for all lanes (scalar loads) and only the weights take the vector memory
 * path, where the _tr8 kernels load each token's activations per lane. The sums then go through wave_tree_f's tree:
 * steps 1 and 2 (v + 16, v + 8) in the wave's registers, steps 3 to 5 (+ 4, + 2, + 1) over the 8 waves through LDS;
 * the same additions in the same order, so bitwise the outputs of the _tr8 kernels. */
LDS static float tr9_red[8u * 9u * 32u];
static inline __attribute__((always_inline)) void gemv_raw_tr9_run(const u32 type, const u32 NTOK, u32 wg, const G u8 *q,
                                                                   const G u8 *xq, G float *y, u32 rows, u32 nb, u32 xs,
                                                                   u32 ys, u32 rs, const G float *bias, const G float *res) {
  const u32 w = (u32)__builtin_amdgcn_readfirstlane(tid() >> 5), l = lane();
  const u32 r0 = 32u * wg, r = r0 + l;
  const u32 mb = nb / 8u, bs = ie_rq_bs(type);
  const G u8 *rowp = q + (unsigned long)(r < rows ? r : r0) * mb * bs; /* past the last row: the first row again */
  const G u8 *xt[9];
  _Pragma("unroll") for (u32 t = 0; t < NTOK; t++) xt[t] = tr8_uniform(xq + (unsigned long)t * xs);
  float a[4][9];
  _Pragma("unroll") for (u32 j = 0; j < 4u; j++)
    _Pragma("unroll") for (u32 t = 0; t < NTOK; t++) a[j][t] = 0.0f;
  for (u32 k0 = 0; k0 < nb; k0 += 32u) {
    _Pragma("unroll") for (u32 j = 0; j < 4u; j++) {
      const u32 b = k0 + w + 8u * j; /* the same in every lane */
      if (b < nb) {
        const G u8 *blk = rowp + (unsigned long)(b >> 3u) * bs;
        _Pragma("unroll") for (u32 t = 0; t < NTOK; t++) a[j][t] += tr8_dot(type, 0, blk, xt[t], nb, b, 1);
      }
    }
  }
  /* IQ1_M / IQ1_S: the partial sums in their grid's LDS (16 KB) once every wave is done with it */
  LDSP float *red = (type == IE_RQ_IQ1_M || type == IE_RQ_IQ1_S) ? (LDSP float *)tr8_g1s : tr9_red;
  if (type == IE_RQ_IQ1_M || type == IE_RQ_IQ1_S) lbarrier();
  /* wave_tree_f, lane i: u_i = p_i + p_(i+16), w_i = u_i + u_(i+8); here i = w */
  _Pragma("unroll") for (u32 t = 0; t < NTOK; t++) red[(w * 9u + t) * 32u + l] = (a[0][t] + a[2][t]) + (a[1][t] + a[3][t]);
  lbarrier();
  for (u32 i = tid(); i < 32u * NTOK; i += NT) { /* x_i = w_i + w_(i+4), y_i = x_i + x_(i+2), the sum y_0 + y_1 */
    const u32 rr = i & 31u, t = i >> 5u, row = r0 + rr;
    float v[8];
    _Pragma("unroll") for (u32 x = 0; x < 8u; x++) v[x] = red[(x * 9u + t) * 32u + rr];
    const float x0 = v[0] + v[4], x1 = v[1] + v[5], x2 = v[2] + v[6], x3 = v[3] + v[7];
    float o = (x0 + x2) + (x1 + x3);
    if (row < rows) {
      if (bias) o = o + bias[row];
      if (res) o = ((const G float *)((const G u8 *)res + (unsigned long)t * rs))[row] + o;
      ((G float *)((G u8 *)y + (unsigned long)t * ys))[row] = o;
    }
  }
}
static inline __attribute__((always_inline)) void gemv_raw_tr8(const u32 type, const G u8 *q, const G u8 *xq, G float *y, u32 rows,
                                                               u32 nb, u32 T, const G float *bias, const G float *res, u32 xs,
                                                               u32 ys, u32 rs, const int nine) {
  if (type == IE_RQ_IQ2_XXS) { /* every thread of the workgroup, before anything returns */
    tr4_xxs_grid[tid()] = TR8_G2C(ie_rq_iq2xxs_grid[tid()]);
    if (tid() < 128u) tr4_ks[tid()] = ie_rq_ksigns64[tid()];
    lbarrier();
  }
#if IE_TR8_LDS
  if (type == IE_RQ_IQ2_XS || type == IE_RQ_IQ3_XXS) {
    if (tid() < 128u) tr4_ks[tid()] = ie_rq_ksigns64[tid()];
  }
  if (type == IE_RQ_IQ2_XS) for (u32 i = tid(); i < 512u; i += NT) tr8_g2xs[i] = TR8_G2C(ie_rq_iq2xs_grid[i]);
  if (type == IE_RQ_IQ2_S) for (u32 i = tid(); i < 1024u; i += NT) tr8_g2s[i] = TR8_G2C(ie_rq_iq2s_grid[i]);
  if (type == IE_RQ_IQ1_S || type == IE_RQ_IQ1_M) for (u32 i = tid(); i < 2048u; i += NT) tr8_g1s[i] = ie_rq_iq1s_grid[i];
  if (type == IE_RQ_IQ3_XXS) tr8_g3xxs[tid()] = ie_rq_iq3xxs_grid[tid()];
  if (type == IE_RQ_IQ3_S) for (u32 i = tid(); i < 512u; i += NT) tr8_g3s[i] = ie_rq_iq3s_grid[i];
  if (type != IE_RQ_IQ2_XXS && type != IE_RQ_Q2_K) lbarrier();
#endif
  const u32 wg = wgid();
#ifdef IE_TR8_ONLY /* debug: only the code of that many tokens (the registers of that case alone) */
  if (T == IE_TR8_ONLY && nine) gemv_raw_tr9_run(type, IE_TR8_ONLY, wg, q, xq, y, rows, nb, xs, ys, rs, bias, res);
  else if (T == IE_TR8_ONLY) gemv_raw_tr8_run(type, 0, IE_TR8_ONLY, IE_TR8_ONLY == 8u ? TR8_R8(type) : IE_TR8_R6, wg, q, xq, y, rows, nb, xs, ys, rs, bias, res);
  return;
#endif
  if (nine) switch (T) {
    case 5u: gemv_raw_tr9_run(type, 5u, wg, q, xq, y, rows, nb, xs, ys, rs, bias, res); return;
    case 6u: gemv_raw_tr9_run(type, 6u, wg, q, xq, y, rows, nb, xs, ys, rs, bias, res); return;
    case 7u: gemv_raw_tr9_run(type, 7u, wg, q, xq, y, rows, nb, xs, ys, rs, bias, res); return;
    case 8u: gemv_raw_tr9_run(type, 8u, wg, q, xq, y, rows, nb, xs, ys, rs, bias, res); return;
    case 9u: gemv_raw_tr9_run(type, 9u, wg, q, xq, y, rows, nb, xs, ys, rs, bias, res); return;
    default: return;
  }
  switch (T) {
    case 5u: gemv_raw_tr8_run(type, 0, 5u, IE_TR8_R5, wg, q, xq, y, rows, nb, xs, ys, rs, bias, res); return;
    case 6u: gemv_raw_tr8_run(type, 0, 6u, IE_TR8_R6, wg, q, xq, y, rows, nb, xs, ys, rs, bias, res); return;
    case 7u: gemv_raw_tr8_run(type, 0, 7u, IE_TR8_R7, wg, q, xq, y, rows, nb, xs, ys, rs, bias, res); return;
    case 8u: gemv_raw_tr8_run(type, 0, 8u, TR8_R8(type), wg, q, xq, y, rows, nb, xs, ys, rs, bias, res); return;
    case 9u: gemv_raw_tr8_run(type, 0, 9u, IE_TR8_R9, wg, q, xq, y, rows, nb, xs, ys, rs, bias, res); return;
    default: return; /* the host sends 5 to 9 tokens to these kernels; fewer go to the _tr4 / _tr kernels */
  }
}
/* ie_gemv_raw_tr8_m holds the code of every type it takes, and takes the registers of the most demanding. IQ1_M
 * (174 registers at 2 rows per wave, 193 at 4) left fewer waves for all, and merged launches came out no faster
 * than separate ones; without it the kernel takes 124, as many as the largest single-type kernel, and IQ1_M
 * multiplies keep their own launch. IE_TR8M_TYPES: the types it takes (bit n: GGML type n); src/hip.c tr8m_type
 * offers no others. At 8 tokens IQ1_S takes 2 rows per wave here, as fast as its own kernel's 4 (the rows per wave
 * do not change a row's result); src/hip.c tr8m_rpw must agree. */
#ifndef IE_TR8M_TYPES
#define IE_TR8M_TYPES (1u << IE_RQ_Q2_K | 1u << IE_RQ_IQ2_XXS | 1u << IE_RQ_IQ2_XS | 1u << IE_RQ_IQ3_XXS | 1u << IE_RQ_IQ1_S | \
                       1u << IE_RQ_IQ2_S | 1u << IE_RQ_IQ1_M | 1u << IE_RQ_IQ3_S)
#endif
/* One matrix of ie_gemv_raw_tr8_m: its type's tables into tr8_tab (every thread, before anything returns), then the
 * rows of workgroup wg of that matrix, as ie_gemv_raw_<type>_tr8 does them. */
static inline __attribute__((always_inline)) void gemv_raw_tr8_mseg(const u32 type, u32 wg, const G u8 *q, const G u8 *xq, G float *y,
                                                                    u32 rows, u32 nb, u32 T, const G float *bias, const G float *res,
                                                                    u32 xs, u32 ys, u32 rs) {
  if (type == IE_RQ_IQ2_XXS || type == IE_RQ_IQ2_XS || type == IE_RQ_IQ3_XXS)
    if (tid() < 128u) tr8_tab[tid()] = ie_rq_ksigns64[tid()];
  if (type == IE_RQ_IQ2_XXS) tr8_tab[TR8_TG + tid()] = TR8_G2C(ie_rq_iq2xxs_grid[tid()]);
  if (type == IE_RQ_IQ2_XS) for (u32 i = tid(); i < 512u; i += NT) tr8_tab[TR8_TG + i] = TR8_G2C(ie_rq_iq2xs_grid[i]);
  if (type == IE_RQ_IQ2_S) for (u32 i = tid(); i < 1024u; i += NT) tr8_tab[TR8_TG + i] = TR8_G2C(ie_rq_iq2s_grid[i]);
  if (type == IE_RQ_IQ1_S || type == IE_RQ_IQ1_M) for (u32 i = tid(); i < 2048u; i += NT) tr8_tab[TR8_TG + i] = ie_rq_iq1s_grid[i];
  if (type == IE_RQ_IQ3_XXS) TR8_TAB32(tid()) = ie_rq_iq3xxs_grid[tid()];
  if (type == IE_RQ_IQ3_S) for (u32 i = tid(); i < 512u; i += NT) TR8_TAB32(i) = ie_rq_iq3s_grid[i];
  if (type != IE_RQ_Q2_K) lbarrier();
  switch (T) {
    case 5u: gemv_raw_tr8_run(type, 1, 5u, IE_TR8_R5, wg, q, xq, y, rows, nb, xs, ys, rs, bias, res); return;
    case 6u: gemv_raw_tr8_run(type, 1, 6u, IE_TR8_R6, wg, q, xq, y, rows, nb, xs, ys, rs, bias, res); return;
    case 7u: gemv_raw_tr8_run(type, 1, 7u, IE_TR8_R7, wg, q, xq, y, rows, nb, xs, ys, rs, bias, res); return;
    case 8u: gemv_raw_tr8_run(type, 1, 8u, IE_TR8_R8, wg, q, xq, y, rows, nb, xs, ys, rs, bias, res); return;
    case 9u: gemv_raw_tr8_run(type, 1, 9u, IE_TR8_R9, wg, q, xq, y, rows, nb, xs, ys, rs, bias, res); return;
    default: return;
  }
}
/* Up to 3 weight multiplies of the same input in one launch (the gate and up of a layer, its q / k / v or qkv / z
 * projections), each matrix of any raw type: workgroups 0 .. g1 - 1 do matrix 0, g1 .. g2 - 1 matrix 1, g2 on matrix
 * 2 (two matrices: rows2 = 0 and type2 = 0, the workgroups past g2 do nothing). Every row goes through the code of
 * ie_gemv_raw_<type>_tr8, so each output is bitwise the same; one launch instead of several saves the GPU's gap
 * between kernels and the tail of each. The host gives each matrix ceil(rows / (8 * tr8m_rpw)) workgroups. */
#define TR8M_SEG(t) \
  case t: \
    if ((IE_TR8M_TYPES) >> t & 1u) gemv_raw_tr8_mseg(t, wg, q, xq, y, rows, nb, T, bias, res, xs, ys, rs); \
    return;
KERNEL ie_gemv_raw_tr8_m(const G u8 *xq, u32 nb, u32 T, u32 xs, u32 g1, u32 g2,
                         const G u8 *q0, G float *y0, u32 rows0, u32 type0, u32 ys0, const G float *res0, u32 rs0, const G float *bias0,
                         const G u8 *q1, G float *y1, u32 rows1, u32 type1, u32 ys1, const G float *res1, u32 rs1, const G float *bias1,
                         const G u8 *q2, G float *y2, u32 rows2, u32 type2, u32 ys2, const G float *res2, u32 rs2, const G float *bias2) {
  const u32 w = wgid(), s = w < g1 ? 0u : w < g2 ? 1u : 2u, wg = w - (s == 0u ? 0u : s == 1u ? g1 : g2);
  const G u8 *q = s == 0u ? q0 : s == 1u ? q1 : q2;
  G float *y = s == 0u ? y0 : s == 1u ? y1 : y2;
  const G float *res = s == 0u ? res0 : s == 1u ? res1 : res2, *bias = s == 0u ? bias0 : s == 1u ? bias1 : bias2;
  const u32 rows = s == 0u ? rows0 : s == 1u ? rows1 : rows2, type = s == 0u ? type0 : s == 1u ? type1 : type2;
  const u32 ys = s == 0u ? ys0 : s == 1u ? ys1 : ys2, rs = s == 0u ? rs0 : s == 1u ? rs1 : rs2;
  switch (type) {
    TR8M_SEG(IE_RQ_Q2_K)
    TR8M_SEG(IE_RQ_IQ2_XXS)
    TR8M_SEG(IE_RQ_IQ2_XS)
    TR8M_SEG(IE_RQ_IQ3_XXS)
    TR8M_SEG(IE_RQ_IQ1_S)
    TR8M_SEG(IE_RQ_IQ2_S)
    TR8M_SEG(IE_RQ_IQ1_M)
    TR8M_SEG(IE_RQ_IQ3_S)
    case IE_RQ_Q8_0:
      gemv_q8q8_mseg(wg, q, xq, y, rows, nb, T, bias, res, xs, ys, rs);
      return;
    default: return;
  }
}
KERNEL ie_gemv_raw_q2k_tr8(const G u8 *q, const G u8 *xq, G float *y, u32 rows, u32 nb, u32 T,
                           const G float *bias, const G float *res, const G float *nw, G float *ny, G u8 *nq,
                           float eps, G u32 *count, u32 xs, u32 ys, u32 rs) {
  (void)nw, (void)ny, (void)nq, (void)eps, (void)count; /* no fused norm */
  gemv_raw_tr8(IE_RQ_Q2_K, q, xq, y, rows, nb, T, bias, res, xs, ys, rs, 0);
}
KERNEL ie_gemv_raw_iq2xxs_tr8(const G u8 *q, const G u8 *xq, G float *y, u32 rows, u32 nb, u32 T,
                           const G float *bias, const G float *res, const G float *nw, G float *ny, G u8 *nq,
                           float eps, G u32 *count, u32 xs, u32 ys, u32 rs) {
  (void)nw, (void)ny, (void)nq, (void)eps, (void)count; /* no fused norm */
  gemv_raw_tr8(IE_RQ_IQ2_XXS, q, xq, y, rows, nb, T, bias, res, xs, ys, rs, 0);
}
KERNEL ie_gemv_raw_iq2xs_tr8(const G u8 *q, const G u8 *xq, G float *y, u32 rows, u32 nb, u32 T,
                           const G float *bias, const G float *res, const G float *nw, G float *ny, G u8 *nq,
                           float eps, G u32 *count, u32 xs, u32 ys, u32 rs) {
  (void)nw, (void)ny, (void)nq, (void)eps, (void)count; /* no fused norm */
  gemv_raw_tr8(IE_RQ_IQ2_XS, q, xq, y, rows, nb, T, bias, res, xs, ys, rs, 0);
}
KERNEL ie_gemv_raw_iq3xxs_tr8(const G u8 *q, const G u8 *xq, G float *y, u32 rows, u32 nb, u32 T,
                           const G float *bias, const G float *res, const G float *nw, G float *ny, G u8 *nq,
                           float eps, G u32 *count, u32 xs, u32 ys, u32 rs) {
  (void)nw, (void)ny, (void)nq, (void)eps, (void)count; /* no fused norm */
  gemv_raw_tr8(IE_RQ_IQ3_XXS, q, xq, y, rows, nb, T, bias, res, xs, ys, rs, 0);
}
KERNEL ie_gemv_raw_iq1s_tr8(const G u8 *q, const G u8 *xq, G float *y, u32 rows, u32 nb, u32 T,
                           const G float *bias, const G float *res, const G float *nw, G float *ny, G u8 *nq,
                           float eps, G u32 *count, u32 xs, u32 ys, u32 rs) {
  (void)nw, (void)ny, (void)nq, (void)eps, (void)count; /* no fused norm */
  gemv_raw_tr8(IE_RQ_IQ1_S, q, xq, y, rows, nb, T, bias, res, xs, ys, rs, 0);
}
KERNEL ie_gemv_raw_iq2s_tr8(const G u8 *q, const G u8 *xq, G float *y, u32 rows, u32 nb, u32 T,
                           const G float *bias, const G float *res, const G float *nw, G float *ny, G u8 *nq,
                           float eps, G u32 *count, u32 xs, u32 ys, u32 rs) {
  (void)nw, (void)ny, (void)nq, (void)eps, (void)count; /* no fused norm */
  gemv_raw_tr8(IE_RQ_IQ2_S, q, xq, y, rows, nb, T, bias, res, xs, ys, rs, 0);
}
KERNEL ie_gemv_raw_iq1m_tr8(const G u8 *q, const G u8 *xq, G float *y, u32 rows, u32 nb, u32 T,
                           const G float *bias, const G float *res, const G float *nw, G float *ny, G u8 *nq,
                           float eps, G u32 *count, u32 xs, u32 ys, u32 rs) {
  (void)nw, (void)ny, (void)nq, (void)eps, (void)count; /* no fused norm */
  gemv_raw_tr8(IE_RQ_IQ1_M, q, xq, y, rows, nb, T, bias, res, xs, ys, rs, 0);
}
KERNEL ie_gemv_raw_iq3s_tr8(const G u8 *q, const G u8 *xq, G float *y, u32 rows, u32 nb, u32 T,
                           const G float *bias, const G float *res, const G float *nw, G float *ny, G u8 *nq,
                           float eps, G u32 *count, u32 xs, u32 ys, u32 rs) {
  (void)nw, (void)ny, (void)nq, (void)eps, (void)count; /* no fused norm */
  gemv_raw_tr8(IE_RQ_IQ3_S, q, xq, y, rows, nb, T, bias, res, xs, ys, rs, 0);
}
static inline __attribute__((always_inline)) void gemv_raw_tr16(const u32 type, const G u8 *q, const G u8 *xq, G float *y, u32 rows,
                                                                u32 nb, u32 T, const G float *bias, const G float *res, u32 xs,
                                                                u32 ys, u32 rs) {
  if (type == IE_RQ_IQ2_XXS) {
    tr4_xxs_grid[tid()] = TR8_G2C(ie_rq_iq2xxs_grid[tid()]);
    if (tid() < 128u) tr4_ks[tid()] = ie_rq_ksigns64[tid()];
    lbarrier();
  }
#if IE_TR8_LDS
  if (type == IE_RQ_IQ2_XS || type == IE_RQ_IQ3_XXS) {
    if (tid() < 128u) tr4_ks[tid()] = ie_rq_ksigns64[tid()];
  }
  if (type == IE_RQ_IQ2_XS) for (u32 i = tid(); i < 512u; i += NT) tr8_g2xs[i] = TR8_G2C(ie_rq_iq2xs_grid[i]);
  if (type == IE_RQ_IQ2_S) for (u32 i = tid(); i < 1024u; i += NT) tr8_g2s[i] = TR8_G2C(ie_rq_iq2s_grid[i]);
  if (type == IE_RQ_IQ1_S || type == IE_RQ_IQ1_M) for (u32 i = tid(); i < 2048u; i += NT) tr8_g1s[i] = ie_rq_iq1s_grid[i];
  if (type == IE_RQ_IQ3_XXS) tr8_g3xxs[tid()] = ie_rq_iq3xxs_grid[tid()];
  if (type == IE_RQ_IQ3_S) for (u32 i = tid(); i < 512u; i += NT) tr8_g3s[i] = ie_rq_iq3s_grid[i];
  if (type != IE_RQ_IQ2_XXS && type != IE_RQ_Q2_K) lbarrier();
#endif
  const u32 wg = wgid();
  switch (T) {
    case 10u: gemv_raw_tr8_run(type, 0, 10u, IE_TR16_R, wg, q, xq, y, rows, nb, xs, ys, rs, bias, res); return;
    case 11u: gemv_raw_tr8_run(type, 0, 11u, IE_TR16_R, wg, q, xq, y, rows, nb, xs, ys, rs, bias, res); return;
    case 12u: gemv_raw_tr8_run(type, 0, 12u, IE_TR16_R, wg, q, xq, y, rows, nb, xs, ys, rs, bias, res); return;
    case 13u: gemv_raw_tr8_run(type, 0, 13u, IE_TR16_R, wg, q, xq, y, rows, nb, xs, ys, rs, bias, res); return;
    case 14u: gemv_raw_tr8_run(type, 0, 14u, IE_TR16_R, wg, q, xq, y, rows, nb, xs, ys, rs, bias, res); return;
    case 15u: gemv_raw_tr8_run(type, 0, 15u, IE_TR16_R, wg, q, xq, y, rows, nb, xs, ys, rs, bias, res); return;
    case 16u: gemv_raw_tr8_run(type, 0, 16u, IE_TR16_R, wg, q, xq, y, rows, nb, xs, ys, rs, bias, res); return;
    default: return;
  }
}
static inline __attribute__((always_inline)) void gemv_raw_tr16_mseg(const u32 type, u32 wg, const G u8 *q, const G u8 *xq, G float *y,
                                                                     u32 rows, u32 nb, u32 T, const G float *bias, const G float *res,
                                                                     u32 xs, u32 ys, u32 rs) {
  if (type == IE_RQ_IQ2_XXS || type == IE_RQ_IQ2_XS || type == IE_RQ_IQ3_XXS)
    if (tid() < 128u) tr8_tab[tid()] = ie_rq_ksigns64[tid()];
  if (type == IE_RQ_IQ2_XXS) tr8_tab[TR8_TG + tid()] = TR8_G2C(ie_rq_iq2xxs_grid[tid()]);
  if (type == IE_RQ_IQ2_XS) for (u32 i = tid(); i < 512u; i += NT) tr8_tab[TR8_TG + i] = TR8_G2C(ie_rq_iq2xs_grid[i]);
  if (type == IE_RQ_IQ2_S) for (u32 i = tid(); i < 1024u; i += NT) tr8_tab[TR8_TG + i] = TR8_G2C(ie_rq_iq2s_grid[i]);
  if (type == IE_RQ_IQ1_S || type == IE_RQ_IQ1_M) for (u32 i = tid(); i < 2048u; i += NT) tr8_tab[TR8_TG + i] = ie_rq_iq1s_grid[i];
  if (type == IE_RQ_IQ3_XXS) TR8_TAB32(tid()) = ie_rq_iq3xxs_grid[tid()];
  if (type == IE_RQ_IQ3_S) for (u32 i = tid(); i < 512u; i += NT) TR8_TAB32(i) = ie_rq_iq3s_grid[i];
  if (type != IE_RQ_Q2_K) lbarrier();
  switch (T) {
    case 10u: gemv_raw_tr8_run(type, 1, 10u, IE_TR16_R, wg, q, xq, y, rows, nb, xs, ys, rs, bias, res); return;
    case 11u: gemv_raw_tr8_run(type, 1, 11u, IE_TR16_R, wg, q, xq, y, rows, nb, xs, ys, rs, bias, res); return;
    case 12u: gemv_raw_tr8_run(type, 1, 12u, IE_TR16_R, wg, q, xq, y, rows, nb, xs, ys, rs, bias, res); return;
    case 13u: gemv_raw_tr8_run(type, 1, 13u, IE_TR16_R, wg, q, xq, y, rows, nb, xs, ys, rs, bias, res); return;
    case 14u: gemv_raw_tr8_run(type, 1, 14u, IE_TR16_R, wg, q, xq, y, rows, nb, xs, ys, rs, bias, res); return;
    case 15u: gemv_raw_tr8_run(type, 1, 15u, IE_TR16_R, wg, q, xq, y, rows, nb, xs, ys, rs, bias, res); return;
    case 16u: gemv_raw_tr8_run(type, 1, 16u, IE_TR16_R, wg, q, xq, y, rows, nb, xs, ys, rs, bias, res); return;
    default: return;
  }
}
#define TR16M_SEG(t) \
  case t: \
    if ((IE_TR8M_TYPES) >> t & 1u) gemv_raw_tr16_mseg(t, wg, q, xq, y, rows, nb, T, bias, res, xs, ys, rs); \
    return;
KERNEL ie_gemv_raw_tr16_m(const G u8 *xq, u32 nb, u32 T, u32 xs, u32 g1, u32 g2,
                          const G u8 *q0, G float *y0, u32 rows0, u32 type0, u32 ys0, const G float *res0, u32 rs0, const G float *bias0,
                          const G u8 *q1, G float *y1, u32 rows1, u32 type1, u32 ys1, const G float *res1, u32 rs1, const G float *bias1,
                          const G u8 *q2, G float *y2, u32 rows2, u32 type2, u32 ys2, const G float *res2, u32 rs2, const G float *bias2) {
  const u32 w = wgid(), s = w < g1 ? 0u : w < g2 ? 1u : 2u, wg = w - (s == 0u ? 0u : s == 1u ? g1 : g2);
  const G u8 *q = s == 0u ? q0 : s == 1u ? q1 : q2;
  G float *y = s == 0u ? y0 : s == 1u ? y1 : y2;
  const G float *res = s == 0u ? res0 : s == 1u ? res1 : res2, *bias = s == 0u ? bias0 : s == 1u ? bias1 : bias2;
  const u32 rows = s == 0u ? rows0 : s == 1u ? rows1 : rows2, type = s == 0u ? type0 : s == 1u ? type1 : type2;
  const u32 ys = s == 0u ? ys0 : s == 1u ? ys1 : ys2, rs = s == 0u ? rs0 : s == 1u ? rs1 : rs2;
  switch (type) {
    TR16M_SEG(IE_RQ_Q2_K)
    TR16M_SEG(IE_RQ_IQ2_XXS)
    TR16M_SEG(IE_RQ_IQ2_XS)
    TR16M_SEG(IE_RQ_IQ3_XXS)
    TR16M_SEG(IE_RQ_IQ1_S)
    TR16M_SEG(IE_RQ_IQ2_S)
    TR16M_SEG(IE_RQ_IQ1_M)
    TR16M_SEG(IE_RQ_IQ3_S)
    case IE_RQ_Q8_0:
      gemv_q8q8_mseg(wg, q, xq, y, rows, nb, T, bias, res, xs, ys, rs);
      return;
    default: return;
  }
}
#undef TR16M_SEG
#define TR16_KERNEL(name, t)                                                                                        \
  KERNEL name(const G u8 *q, const G u8 *xq, G float *y, u32 rows, u32 nb, u32 T, const G float *bias,              \
              const G float *res, const G float *nw, G float *ny, G u8 *nq, float eps, G u32 *count, u32 xs, u32 ys,\
              u32 rs) {                                                                                             \
    (void)nw, (void)ny, (void)nq, (void)eps, (void)count;                                                           \
    gemv_raw_tr16(t, q, xq, y, rows, nb, T, bias, res, xs, ys, rs);                                                 \
  }
TR16_KERNEL(ie_gemv_raw_q2k_tr16, IE_RQ_Q2_K)
TR16_KERNEL(ie_gemv_raw_iq2xxs_tr16, IE_RQ_IQ2_XXS)
TR16_KERNEL(ie_gemv_raw_iq2xs_tr16, IE_RQ_IQ2_XS)
TR16_KERNEL(ie_gemv_raw_iq3xxs_tr16, IE_RQ_IQ3_XXS)
TR16_KERNEL(ie_gemv_raw_iq1s_tr16, IE_RQ_IQ1_S)
TR16_KERNEL(ie_gemv_raw_iq2s_tr16, IE_RQ_IQ2_S)
TR16_KERNEL(ie_gemv_raw_iq1m_tr16, IE_RQ_IQ1_M)
TR16_KERNEL(ie_gemv_raw_iq3s_tr16, IE_RQ_IQ3_S)
#undef TR16_KERNEL
/* The _tr9 kernels (gemv_raw_tr9_run): the same arguments and outputs, ceil(rows / 32) workgroups. Built only with
 * IE_TR9=1 (tools/raw_gemv_bench.py -tr9); the engine does not use them. Measured 2026-11-04 against the _tr8
 * kernels: bitwise the same everywhere; 6 tokens -17% to +10% by type and shape (iq2s, iq2xs, iq1m with many rows
 * ahead; iq2xxs, iq3xxs, q2k behind), 8 tokens 6-94% slower (the activations of 8 tokens overflow the scalar
 * registers), so no gain worth a per-shape choice. */
#ifndef IE_TR9
#define IE_TR9 0
#endif
#if IE_TR9
#define TR9_KERNEL(name, t)                                                                                        \
  KERNEL name(const G u8 *q, const G u8 *xq, G float *y, u32 rows, u32 nb, u32 T, const G float *bias,             \
              const G float *res, const G float *nw, G float *ny, G u8 *nq, float eps, G u32 *count, u32 xs, u32 ys, \
              u32 rs) {                                                                                              \
    (void)nw, (void)ny, (void)nq, (void)eps, (void)count;                                                           \
    gemv_raw_tr8(t, q, xq, y, rows, nb, T, bias, res, xs, ys, rs, 1);                                               \
  }
TR9_KERNEL(ie_gemv_raw_q2k_tr9, IE_RQ_Q2_K)
TR9_KERNEL(ie_gemv_raw_iq2xxs_tr9, IE_RQ_IQ2_XXS)
TR9_KERNEL(ie_gemv_raw_iq2xs_tr9, IE_RQ_IQ2_XS)
TR9_KERNEL(ie_gemv_raw_iq3xxs_tr9, IE_RQ_IQ3_XXS)
TR9_KERNEL(ie_gemv_raw_iq1s_tr9, IE_RQ_IQ1_S)
TR9_KERNEL(ie_gemv_raw_iq2s_tr9, IE_RQ_IQ2_S)
TR9_KERNEL(ie_gemv_raw_iq1m_tr9, IE_RQ_IQ1_M)
TR9_KERNEL(ie_gemv_raw_iq3s_tr9, IE_RQ_IQ3_S)
#endif
/* MAT_IQ4XS for 5 to 16 tokens, 2 rows per wave: as ie_gemv_iq4xsq8_tr (the same blocks per lane in the same order,
 * the same fma per row and token, so the sums are bitwise the same), with each token's activation loads shared by the
 * wave's two rows, the table-mapped weight words made once per row and block, and lane t finishing token t (as
 * gemv_raw_tr8_run). rows / 16 workgroups; src/hip.c launches it from the _tr arguments (IE_IQ4_TR8=0: ie_gemv_iq4xsq8_tr). */
#define IQ4_TR8_R 2u
#define IQ4_TR8_T 9u
#define IQ4_TR16_T 16u
static inline __attribute__((always_inline)) void gemv_iq4xs_tr_run(const u32 MAXT, const G u32 *qw, const G u16 *qs,
                                                                    const G u8 *xq, G float *y, u32 rows, u32 nb, u32 T,
                                                                    const G float *bias, const G float *res, u32 xs,
                                                                    u32 ys, u32 rs) {
#pragma clang fp contract(off)
  const u32 r0 = ie_gemv_row(wgid(), (u32)__builtin_amdgcn_readfirstlane(tid() >> 5)) * IQ4_TR8_R, l = lane();
  if (r0 >= rows || T == 0u) return;
  const G u16 *smr[IQ4_TR8_R];
  const G f16 *ddr[IQ4_TR8_R];
  u32 rr[IQ4_TR8_R];
  float acc[IQ4_TR8_R][IQ4_TR16_T];
#pragma clang loop unroll(full)
  for (u32 q = 0; q < IQ4_TR8_R; q++) {
    rr[q] = r0 + q < rows ? r0 + q : r0; /* a row past the end: row r0 again, not stored */
    smr[q] = qs + ie_q4k_sm(rr[q], 0u, nb);
    ddr[q] = (const G f16 *)qs + ie_q4k_dd(rows, rr[q], 0u, nb);
#pragma clang loop unroll(full)
    for (u32 j = 0; j < MAXT; j++) acc[q][j] = 0.0f;
  }
  for (u32 t = 0; ie_lane_blk(l, t) < nb; t += GEMV_U) {
    u32x4 w4[GEMV_U][IQ4_TR8_R];
    u32 sm[GEMV_U][IQ4_TR8_R], bk[GEMV_U];
    float dv[GEMV_U][IQ4_TR8_R];
    int ok[GEMV_U];
    for (u32 k = 0; k < GEMV_U; k++) { /* the weight loads of the step first */
      ok[k] = ie_lane_blk(l, t + k) < nb;
      bk[k] = ok[k] ? ie_lane_blk(l, t + k) : ie_lane_blk(l, t);
      for (u32 q = 0; q < IQ4_TR8_R; q++) {
        w4[k][q] = *(const G u32x4 *)(qw + ie_q4_dst_word(rr[q], bk[k], 0u, nb));
        sm[k][q] = smr[q][bk[k]];
        dv[k][q] = (float)ddr[q][(bk[k] >> 3) * 2u];
      }
    }
    for (u32 k = 0; k < GEMV_U; k++) {
      if (!ok[k]) continue; /* past nb (only some lanes, at the end): the sums stay */
      const u32 b = bk[k];
      u32 wm[IQ4_TR8_R][8];
      float sc[IQ4_TR8_R];
      for (u32 q = 0; q < IQ4_TR8_R; q++) {
        const u32 wq[4] = {w4[k][q].x, w4[k][q].y, w4[k][q].z, w4[k][q].w};
        for (u32 w = 0; w < 4u; w++) {
          wm[q][2u * w] = ie_iq4_map(wq[w] & 0x0F0F0F0Fu);
          wm[q][2u * w + 1u] = ie_iq4_map((wq[w] >> 4u) & 0x0F0F0F0Fu);
        }
        sc[q] = dv[k][q] * (float)((int)(sm[k][q] & 63u) - 32);
      }
#pragma clang loop unroll(full)
      for (u32 j = 0; j < MAXT; j++) {
        if (j < T) { /* uniform */
          const G u8 *xj = xq + (unsigned long)j * xs;
          const G u32 *aw = (const G u32 *)xj;
          const u32x4 a0 = *(const G u32x4 *)(aw + b * 8u), a1 = *(const G u32x4 *)(aw + b * 8u + 4u);
          const float da = ((const G float *)(xj + 32u * nb))[b];
          const u32 av[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
          for (u32 q = 0; q < IQ4_TR8_R; q++) {
            u32 d = 0u; /* as ie_iq4_dot */
            for (u32 w = 0; w < 4u; w++) d = ie_dot4_ss(ie_dot4_ss(d, wm[q][2u * w], av[w]), wm[q][2u * w + 1u], av[4u + w]);
            acc[q][j] = __builtin_fmaf(sc[q] * (float)(int)d, da, acc[q][j]);
          }
        }
      }
    }
  }
  /* lane t (< T) finishes token t with the sums of lane 0, the epilogue as epilogue(): bias, then the residual */
  float o[IQ4_TR8_R];
#pragma clang loop unroll(full)
  for (u32 q = 0; q < IQ4_TR8_R; q++) {
    o[q] = 0.0f;
#pragma clang loop unroll(full)
    for (u32 j = 0; j < MAXT; j++) {
      if (j < T) { /* uniform */
        const float s = I2F(__builtin_amdgcn_readlane(F2I(wave_tree_f(acc[q][j])), 0));
        if (l == j) o[q] = s;
      }
    }
  }
  if (l < T) {
    const G float *rt = res ? (const G float *)((const G u8 *)res + (unsigned long)l * rs) : res;
    G float *yt = (G float *)((G u8 *)y + (unsigned long)l * ys);
    for (u32 q = 0; q < IQ4_TR8_R; q++) {
      if (r0 + q >= rows) continue;
      float v = o[q];
      if (bias) v = v + bias[r0 + q];
      if (rt) v = rt[r0 + q] + v;
      yt[r0 + q] = v;
    }
  }
}
KERNEL ie_gemv_iq4xsq8_tr8(const G u32 *qw, const G u16 *qs, const G u8 *xq, G float *y, u32 rows, u32 nb, u32 T,
                           const G float *bias, const G float *res, u32 xs, u32 ys, u32 rs) {
  gemv_iq4xs_tr_run(IQ4_TR8_T, qw, qs, xq, y, rows, nb, T, bias, res, xs, ys, rs);
}
KERNEL ie_gemv_iq4xsq8_tr16(const G u32 *qw, const G u16 *qs, const G u8 *xq, G float *y, u32 rows, u32 nb, u32 T,
                            const G float *bias, const G float *res, u32 xs, u32 ys, u32 rs) {
  gemv_iq4xs_tr_run(IQ4_TR16_T, qw, qs, xq, y, rows, nb, T, bias, res, xs, ys, rs);
}
#include "ie_raw_swiglu.inc"
#endif /* !IE_MEGA */

/* Prompt chunks of raw blocks on the matrix cores (not in the megakernel). */
#include "ie_gemm_raw.inc"
#include "ie_raw_t16.inc"
/* Prompt-chunk attention at long positions (not in the megakernel; it reads fp16 or q8 KV, so the 4-bit
 * build leaves it out and prompt chunks use ie_attn_fa2 there). */
#if !defined(IE_KV_Q4) && !defined(IE_SALUKI_ATTN_MP)
#include "ie_attn_pl.inc"
#endif
#include "ie_gdn_wmma.inc"
#include "ie_norm_fuse.inc"

/* Overflow-free tanhf for inkling2 gates, SITU softcap, and logit softcapping (no libcall under -nogpulib). */
static inline float ie_tanhf_s(float x) {
  const float ax = x >= 0.0f ? x : -x;
  if (ax > 20.0f) return x >= 0.0f ? 1.0f : -1.0f;
  if (ax < 1e-3f) return x * (1.0f - (1.0f / 3.0f) * x * x);
  const float e = __builtin_expf(-2.0f * ax);
  const float t = (1.0f - e) / (1.0f + e);
  return x >= 0.0f ? t : -t;
}

static inline const G u8 *rq_ptr_u(const G u8 *p) {
  const unsigned long v = (unsigned long)p;
  const u32 lo = (u32)__builtin_amdgcn_readfirstlane((u32)v), hi = (u32)__builtin_amdgcn_readfirstlane((u32)(v >> 32u));
  return (const G u8 *)(((unsigned long)hi << 32u) | (unsigned long)lo);
}

/* Batched residual add over T tokens (grid y). Safe when c aliases a or b. */
KERNEL ie_add_t(const G float *a, const G float *b, G float *c, u32 n, u32 as, u32 bs, u32 cs) {
  const u32 i = wgid() * NT + tid();
  if (i >= n) return;
  a = TOKC(a, as), b = TOKC(b, bs), c = TOK(c, cs);
  c[i] = a[i] + b[i];
}

/* Batched KV cache store over T tokens (grid y), supporting ring kv_len and fp16/f32/q8/q4 KV. */
KERNEL ie_kv_store_t(const G float *k, const G float *v, G kvt *kc, G kvt *vc, u32 hd, u32 n_kv, u32 pos0, u32 kv_len,
                     u32 ks, u32 vs) {
  const u32 t = tokid(), p = (pos0 + t) % kv_len;
  k = TOKC(k, ks), v = TOKC(v, vs);
#ifdef IE_KV_QUANT
  const u32 b = wgid() * 8u + (tid() >> 5), nb_h = hd >> 5;
  const u32 kh = b / nb_h, j = (b % nb_h) * 32u + lane();
  if (kh < n_kv) {
    const u32 kvd = n_kv * hd;
    (void)kvd;
    kvq_store(k[kh * hd + j], (G u8 *)KVROWP(kc, p, kh), hd, j);
    kvq_store(v[kh * hd + j], (G u8 *)KVROWP(vc, p, kh), hd, j);
  }
#else
  const u32 i = wgid() * NT + tid(), n = n_kv * hd;
  if (i < n) {
    const unsigned long off = (unsigned long)p * n + i;
    kc[off] = k[i];
    vc[off] = v[i];
  }
#endif
}

KERNEL ie_sconv_ring_store(const G float *a, G float *ring, u32 n, u32 pos0, u32 T, u32 as) {
  const u32 i = wgid() * NT + tid();
  if (i >= n) return;
  const u32 k0 = T > 4u ? T - 4u : 0u;
  for (u32 t = k0; t < T; t++) {
    const G float *at = (const G float *)((const G u8 *)a + (unsigned long)t * as);
    ring[i * 4u + ((pos0 + t) & 3u)] = at[i];
  }
}

/* Inkling2 final logit softcap + unpadded mask: j < unpadded ? cap * tanh(a[j] / cap) : -1e30f (grid y = T). */
KERNEL ie_logit_cap(const G float *a, G float *b, u32 n, u32 unpadded, float cap, u32 as, u32 bs) {
  const u32 i = wgid() * NT + tid();
  if (i >= n) return;
  a = TOKC(a, as), b = TOK(b, bs);
  if (i < unpadded) {
    const float x = a[i];
    b[i] = cap > 0.0f ? cap * ie_tanhf_s(x / cap) : x;
  } else {
    b[i] = -1e30f;
  }
}

#ifndef IE_MEGA
/* Stage the lookup table for a raw GGUF IQ/K type into a 16 KiB LDS buffer (caller runs lbarrier). */
static inline void raw_stage_lut_lds(u32 type, LDSP ie_rq_u64 *lut) {
  switch (type) {
    case IE_RQ_IQ2_XXS:
      lut[tid()] = ie_rq_iq2xxs_grid[tid()];
      if (tid() < 128u) lut[256u + tid()] = ie_rq_ksigns64[tid()];
      break;
    case IE_RQ_IQ2_XS:
      for (u32 i = tid(); i < 512u; i += NT) lut[i] = ie_rq_iq2xs_grid[i];
      if (tid() < 128u) lut[512u + tid()] = ie_rq_ksigns64[tid()];
      break;
    case IE_RQ_IQ2_S:
      for (u32 i = tid(); i < 1024u; i += NT) lut[i] = ie_rq_iq2s_grid[i];
      break;
    case IE_RQ_IQ3_XXS:
      ((LDSP u32 *)lut)[tid()] = ie_rq_iq3xxs_grid[tid()];
      if (tid() < 128u) lut[128u + tid()] = ie_rq_ksigns64[tid()];
      break;
    case IE_RQ_IQ3_S:
      for (u32 i = tid(); i < 512u; i += NT) ((LDSP u32 *)lut)[i] = ie_rq_iq3s_grid[i];
      break;
    case IE_RQ_IQ1_S:
    case IE_RQ_IQ1_M:
      for (u32 i = tid(); i < 2048u; i += NT) lut[i] = ie_rq_iq1s_grid[i];
      break;
    default: break;
  }
}

/* One decode token (K active expert slots in grid.y) for MAT_RAWQ expert weights. */
KERNEL ie_gexp_raw(const G u8 *qw, const G u8 *xq, G float *y, u32 rows, u32 nb, const G u32 *route, u32 q_bytes,
                   u32 astr, u32 bstr, u32 type) {
  static LDS ie_rq_u64 lut[2048];
  type = (u32)__builtin_amdgcn_readfirstlane(type);
  raw_stage_lut_lds(type, lut);
  lbarrier();
  const u32 s = tokid(), e = route[s];
  const u32 wv = (u32)__builtin_amdgcn_readfirstlane(tid() >> 5);
  const u32 r = ie_gemv_row(wgid(), wv), l = lane();
  if (r < rows) {
    const u32 mb = nb / 8u, bs = ie_rq_bs(type);
    const G u8 *row = rq_ptr_u(qw + (unsigned long)e * q_bytes + (unsigned long)r * mb * bs);
    const G u8 *xp = rq_ptr_u(xq + (unsigned long)s * astr);
    float acc = 0.0f;
    if (type == IE_RQ_IQ3_XXS) {
      for (u32 b = l; b < nb; b += 32u) acc += ie_rq_dot_row_lds(IE_RQ_IQ3_XXS, row, xp, nb, b, lut);
    } else {
      for (u32 b = l; b < nb; b += 32u) acc += ie_rq_dot_row_lds(type, row, xp, nb, b, lut);
    }
    acc = wave_tree_f(acc);
    if (l == 0u) ((G float *)((G u8 *)y + (unsigned long)s * bstr))[r] = acc;
  }
}

/* Grouped multi-token MAT_RAWQ expert GEMV fallback (any nb % 8 == 0, low VGPRs). 16 rows/WG, 4 pairs/step. */
KERNEL ie_gexp_raw_t(const G u8 *qw, const G u8 *X, G float *Y, u32 rows, u32 nb, const G u32 *list,
                     const G u32 *offs, u32 np, u32 q_bytes, u32 xs, u32 ys, u32 xdiv, u32 type,
                     const G float *res, u32 rs) {
  static LDS ie_rq_u64 lut[2048];
  type = (u32)__builtin_amdgcn_readfirstlane(type);
  const u32 e = tokid(), p0 = list ? offs[e] : 0u, p1 = list ? offs[e + 1u] : np, rb = wgid() * 16u;
  if (p0 >= p1 || rb >= rows) return;
  raw_stage_lut_lds(type, lut);
  lbarrier();
  const u32 l = lane(), wv = (u32)__builtin_amdgcn_readfirstlane(tid() >> 5);
  const u32 r0 = rb + 2u * wv, r1 = r0 + 1u;
  if (r0 >= rows) return;
  const u32 mb = nb / 8u, bs = ie_rq_bs(type);
  const G u8 *base = qw + (unsigned long)e * q_bytes;
  const G u8 *row0 = rq_ptr_u(base + (unsigned long)r0 * mb * bs);
  const G u8 *row1 = rq_ptr_u(base + (unsigned long)(r1 < rows ? r1 : r0) * mb * bs);
  for (u32 pb = p0; pb < p1; pb += 4u) {
    const u32 nj = p1 - pb < 4u ? p1 - pb : 4u;
    u32 pid[4];
    const G u8 *xp[4];
#pragma unroll
    for (u32 j = 0; j < 4u; j++) {
      const u32 pj = pb + (j < nj ? j : 0u);
      pid[j] = list ? list[pj] : pj;
      xp[j] = rq_ptr_u(X + (unsigned long)(pid[j] / xdiv) * xs);
    }
    float a0[4] = {0.0f, 0.0f, 0.0f, 0.0f}, a1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (type == IE_RQ_IQ3_XXS) {
      for (u32 b = l; b < nb; b += 32u) {
#pragma unroll
        for (u32 j = 0; j < 4u; j++) {
          if (j < nj) {
            a0[j] += ie_rq_dot_row_lds(IE_RQ_IQ3_XXS, row0, xp[j], nb, b, lut);
            if (r1 < rows) a1[j] += ie_rq_dot_row_lds(IE_RQ_IQ3_XXS, row1, xp[j], nb, b, lut);
          }
        }
      }
    } else {
      for (u32 b = l; b < nb; b += 32u) {
#pragma unroll
        for (u32 j = 0; j < 4u; j++) {
          if (j < nj) {
            a0[j] += ie_rq_dot_row_lds(type, row0, xp[j], nb, b, lut);
            if (r1 < rows) a1[j] += ie_rq_dot_row_lds(type, row1, xp[j], nb, b, lut);
          }
        }
      }
    }
#pragma unroll
    for (u32 j = 0; j < 4u; j++) {
      if (j < nj) {
        const float v0 = wave_tree_f(a0[j]), v1 = r1 < rows ? wave_tree_f(a1[j]) : 0.0f;
        if (l == 0u) {
          G float *yp = (G float *)((G u8 *)Y + (unsigned long)pid[j] * ys);
          const G float *rp = res ? (const G float *)((const G u8 *)res + (unsigned long)pid[j] * rs) : 0;
          yp[r0] = rp ? rp[r0] + v0 : v0;
          if (r1 < rows) yp[r1] = rp ? rp[r1] + v1 : v1;
        }
      }
    }
  }
}

/* Grouped WMMA matrix-core prefill GEMM for MAT_RAWQ experts (rows % 32 == 0, nb >= 8 && nb % 8 == 0).
 * Uses 128 rows x 32 pairs per WG tile, exact per-32 Q8_0 activation scales. */
typedef struct {
  u8 x[2][32u * RQ_LS] __attribute__((aligned(16)));
  float sx[2][RQ_KB * 32u] __attribute__((aligned(32)));
  u32 lut[2048] __attribute__((aligned(16)));
  float lsa[2][2u * RQ_KB * 32u] __attribute__((aligned(16)));
  u32 pid[32];
} rq_exp_lds_t;

KERNEL ie_gemm_rq_exp_iq3xxs(const G u8 *qw, const G u8 *X, G float *Y, u32 rows, u32 nb, const G u32 *list,
                              const G u32 *offs, u32 np, u32 q_bytes, u32 xs, u32 ys, u32 xdiv,
                              const G float *res, u32 rs) {
  static LDS rq_exp_lds_t lds;
  const u32 type = IE_RQ_IQ3_XXS;
  if (rows == 0u || (rows & 31u) != 0u || nb < 8u || (nb & 7u) != 0u || !qw || !X) return;
  const u32 bs = ie_rq_bs(type);
  const u32 e = tokid(), p0 = list ? offs[e] : 0u, p1 = list ? offs[e + 1u] : np;
  const u32 rbase = wgid() * 128u;
  if (p0 >= p1 || rbase >= rows) return;

  const u32 t0 = tid(), w = t0 >> 5u, l = lane(), h = l >> 4u;
  const u32 row = rbase + 16u * w + (l & 15u), rr = row < rows ? row : rows - 1u;
  const u32 mb = nb >> 3u, nc = 2u * mb;
  const G u8 *rowp = qw + (unsigned long)e * q_bytes + (unsigned long)rr * mb * bs;
  rq_stage_lut_raw(type, (LDSP ie_rq_u64 *)0, lds.lut, 0);

  u32 xso_ = xs, yso_ = ys, rso_ = rs;
  __asm__ volatile("" : "+v"(xso_), "+v"(yso_), "+v"(rso_));
  const u32 tk_ld = t0 >> 3u, pc_ld = t0 & 7u, ts_ld = t0 & 31u;

  for (u32 pb = p0; pb < p1; pb += 32u) {
    if (pb > p0) barrier();
    const u32 nj = p1 - pb < 32u ? p1 - pb : 32u;
    if (t0 < 32u) {
      const u32 pj = pb + (t0 < nj ? t0 : 0u);
      lds.pid[t0] = list ? list[pj] : pj;
    }
    barrier();
    const G u8 *xp = X + (unsigned long)(lds.pid[tk_ld] / xdiv) * xso_ + pc_ld * 16u;
    const G float *sxp = (const G float *)(X + (unsigned long)(lds.pid[ts_ld] / xdiv) * xso_ + 32ul * nb);

    u32x4 rx = *(const G u32x4 *)xp;
    f32x4 rsx = t0 < 32u ? rq_load_f32x4(sxp) : (f32x4)(0.0f);
    *(LDSP u32x4 *)(lds.x[0] + tk_ld * RQ_LS + pc_ld * 16u) = rx;
    if (t0 < 32u) {
      lds.sx[0][0u * 32u + t0] = rsx.x;
      lds.sx[0][1u * 32u + t0] = rsx.y;
      lds.sx[0][2u * 32u + t0] = rsx.z;
      lds.sx[0][3u * 32u + t0] = rsx.w;
    }

    rq_hblk_t cur = rq_hload(type, rowp, 0u, h);
    barrier();

    f8 acc[2];
    acc[0] = (f8)(0.0f), acc[1] = (f8)(0.0f);
#pragma unroll 1
    for (u32 c = 0; c < nc; c++) {
      const u32 bf = c & 1u, hb = c & 1u;
      const int more = c + 1u < nc;
      const u32 cn = more ? c + 1u : c;
      const rq_hblk_t nxt = rq_hload(type, rowp + (unsigned long)(cn >> 1u) * bs, cn & 1u, h);
      if (more) {
        const u32 kb = 4u * (c + 1u);
        rx = *(const G u32x4 *)(xp + kb * 32u);
        if (t0 < 32u) rsx = rq_load_f32x4(sxp + kb);
      }
      __builtin_amdgcn_sched_barrier(0);

      const LDSP u8 *lx = lds.x[bf];
      const LDSP float *lsx = lds.sx[bf];
      const LDSP float *lsa = lds.lsa[bf];
#pragma unroll
      for (u32 k = 0; k < RQ_KB; k++) {
        v2i a0[2], a1[2];
        f8 dx[2];
#pragma unroll
        for (u32 j = 0; j < 2u; j++) {
          const LDSP u8 *pa = lx + (16u * j + (l & 15u)) * RQ_LS + k * 32u + 8u * h;
          a0[j] = *(const LDSP v2i *)pa;
          a1[j] = *(const LDSP v2i *)(pa + 16u);
          dx[j] = *(const LDSP f8 *)(lsx + k * 32u + 16u * j + 8u * h);
        }
        const rq_sub_t dc = rq_hdec(type, &cur, (const LDSP ie_rq_u64 *)0, lds.lut, hb, k, h);
        rq_swg_step(type, &dc, a0, a1, dx, lsa + (2u * k) * 32u, h, acc);
      }

      if (more) {
        const u32 nbf = bf ^ 1u;
        *(LDSP u32x4 *)(lds.x[nbf] + tk_ld * RQ_LS + pc_ld * 16u) = rx;
        if (t0 < 32u) {
          lds.sx[nbf][0u * 32u + t0] = rsx.x;
          lds.sx[nbf][1u * 32u + t0] = rsx.y;
          lds.sx[nbf][2u * 32u + t0] = rsx.z;
          lds.sx[nbf][3u * 32u + t0] = rsx.w;
        }
        lbarrier();
      }
      cur = nxt;
    }

    if (row < rows) {
#pragma unroll
      for (u32 j = 0; j < 2u; j++) {
#pragma unroll
        for (u32 v = 0; v < 8u; v++) {
          const u32 slot = 16u * j + 8u * h + v;
          if (slot < nj) {
            const u32 pid = lds.pid[slot];
            G float *yp = (G float *)((G u8 *)Y + (unsigned long)pid * yso_);
            const G float *rp = res ? (const G float *)((const G u8 *)res + (unsigned long)pid * rso_) : 0;
            const float val = acc[j][v];
            yp[row] = rp ? rp[row] + val : val;
          }
        }
      }
    }
  }
}

/* Inkling2 per-head L2 clip (+ optional scale v + optional tau log-scaling) when clamp > 0,
 * or unweighted per-head RMSNorm (+ optional scale v) when clamp == 0. One wave per head, 8 heads/WG, grid y = T. */
KERNEL ie_vclip(const G float *a, G float *b, const G float *v, u32 nh, u32 hd, float clamp, u32 norope, float escale,
                u32 win, u32 pos0, u32 as, u32 bs) {
  const u32 t = tokid(), h = wgid() * 8u + (tid() >> 5), l = lane();
  if (h >= nh) return;
  a = TOKC(a, as) + (unsigned long)h * hd;
  b = TOK(b, bs) + (unsigned long)h * hd;
  const G float *vp = v ? v + (unsigned long)h * hd : 0;

  if (hd <= 256u) {
    float xs[8];
    float ss = 0.0f;
    for (u32 j = 0; j < 8u; j++) {
      const u32 i = l + 32u * j;
      float val = i < hd ? a[i] : 0.0f;
      if (clamp > 0.0f && vp && i < hd) val *= vp[i];
      xs[j] = val;
      ss += val * val;
    }
    ss = wave_sum_all(ss);
    float f;
    if (clamp > 0.0f) {
      f = clamp / (__builtin_sqrtf(ss) + 1e-6f);
      if (f > 1.0f) f = 1.0f;
      if (norope) {
        const float ratio = (float)(pos0 + t + 1u) / (float)win;
        if (ratio > 1.0f) f *= 1.0f + escale * __builtin_logf(ratio);
      }
    } else {
      f = 1.0f / __builtin_sqrtf(ss / (float)hd + escale);
    }
    for (u32 j = 0; j < 8u; j++) {
      const u32 i = l + 32u * j;
      if (i < hd) {
        float outv = xs[j] * f;
        if (clamp == 0.0f && vp) outv *= vp[i];
        b[i] = outv;
      }
    }
  } else {
    float ss = 0.0f;
    for (u32 i = l; i < hd; i += 32u) {
      float val = a[i];
      if (clamp > 0.0f && vp) val *= vp[i];
      ss += val * val;
    }
    ss = wave_sum_all(ss);
    float f;
    if (clamp > 0.0f) {
      f = clamp / (__builtin_sqrtf(ss) + 1e-6f);
      if (f > 1.0f) f = 1.0f;
      if (norope) {
        const float ratio = (float)(pos0 + t + 1u) / (float)win;
        if (ratio > 1.0f) f *= 1.0f + escale * __builtin_logf(ratio);
      }
    } else {
      f = 1.0f / __builtin_sqrtf(ss / (float)hd + escale);
    }
    for (u32 i = l; i < hd; i += 32u) {
      float outv = a[i] * f;
      if (vp) outv *= vp[i];
      b[i] = outv;
    }
  }
}

/* Inkling2 depth-attention mixing over M slots of size n floats (0..M-2 or 0..M-1 in a, optional last in c),
 * with K queries in q[0..K-1]. One workgroup per token (grid y = T). */
#define AR_MAXM 64u
#define AR_MAXK 8u
KERNEL ie_attn_res(const G float *a, const G float *c, const G float *q, G float *b, u32 M, u32 K, u32 n, float eps,
                   u32 as, u32 cs, u32 bs, int has_c) {
  static LDS float ar_red[8][AR_MAXK + 1u];
  static LDS float ar_inv[AR_MAXM];
  static LDS float ar_prob[AR_MAXK][AR_MAXM];
  if (M == 0u || M > AR_MAXM || K == 0u || K > AR_MAXK) return;
  const u32 w = tid() >> 5, l = lane();
  a = TOKC(a, as), b = TOK(b, bs);
  if (has_c) c = TOKC(c, cs);
  const u32 n_a = has_c ? (M - 1u) : M;
  const float inv_sqn = 1.0f / __builtin_sqrtf((float)n);

  for (u32 s = 0; s < M; s++) {
    const G float *sp = s < n_a ? (a + (unsigned long)s * n) : c;
    float sq = 0.0f;
    float dt[AR_MAXK];
    for (u32 k = 0; k < K; k++) dt[k] = 0.0f;
    for (u32 i = tid(); i < n; i += NT) {
      const float x = sp[i];
      sq += x * x;
      for (u32 k = 0; k < K; k++) dt[k] += x * q[(unsigned long)k * n + i];
    }
    sq = wave_sum_all(sq);
    if (l == 0u) ar_red[w][0] = sq;
    for (u32 k = 0; k < K; k++) {
      const float dk = wave_sum_all(dt[k]);
      if (l == 0u) ar_red[w][1u + k] = dk;
    }
    barrier();
    if (tid() == 0u) {
      float sum_sq = 0.0f;
      for (u32 x = 0; x < 8u; x++) sum_sq += ar_red[x][0];
      const float inv_s = 1.0f / __builtin_sqrtf(sum_sq / (float)n + eps);
      ar_inv[s] = inv_s;
      for (u32 k = 0; k < K; k++) {
        float sum_d = 0.0f;
        for (u32 x = 0; x < 8u; x++) sum_d += ar_red[x][1u + k];
        ar_prob[k][s] = sum_d * inv_s * inv_sqn;
      }
    }
    barrier();
  }
  if (tid() == 0u) {
    for (u32 k = 0; k < K; k++) {
      float mx = ar_prob[k][0];
      for (u32 s = 1u; s < M; s++) mx = __builtin_fmaxf(mx, ar_prob[k][s]);
      float ls = 0.0f;
      for (u32 s = 0; s < M; s++) {
        const float e = __builtin_expf(ar_prob[k][s] - mx);
        ar_prob[k][s] = e;
        ls += e;
      }
      const float inv_l = 1.0f / ls;
      for (u32 s = 0; s < M; s++) ar_prob[k][s] *= inv_l;
    }
  }
  barrier();
  for (u32 i = tid(); i < n; i += NT) {
    for (u32 k = 0; k < K; k++) {
      float acc = 0.0f;
      for (u32 s = 0; s < M; s++) {
        const G float *sp = s < n_a ? (a + (unsigned long)s * n) : c;
        acc += ar_prob[k][s] * (sp[i] * ar_inv[s]);
      }
      b[(unsigned long)k * n + i] = acc;
    }
  }
}

/* Inkling2 loop controller gate: b = (1 - tanh(f)) * a + tanh(g) * c, where gt holds [f(n) | g(n)]. */
KERNEL ie_loop_gate(const G float *a, const G float *c, const G float *gt, G float *b, u32 n, u32 as, u32 cs, u32 gs,
                    u32 bs) {
  const u32 i = wgid() * NT + tid();
  if (i >= n) return;
  a = TOKC(a, as), c = TOKC(c, cs), gt = TOKC(gt, gs), b = TOK(b, bs);
  const float f = ie_tanhf_s(gt[i]), g = ie_tanhf_s(gt[n + i]);
  b[i] = (1.0f - f) * a[i] + g * c[i];
}

/* Inkling2 4-tap causal short convolution: static v[n][4] ([t-3, t-2, t-1, t]) + optional dynamic c[nh][4]
 * ([lag 0..3]), ring[n][4]. When T == 1, writes ring in-place; when T > 1, ie_sconv_ring_store updates ring after. */
KERNEL ie_sconv(const G float *a, const G float *v, const G float *c, G float *ring, G float *b, u32 n, u32 nh,
                float escale, u32 pos0, u32 T, u32 as, u32 cs, u32 bs) {
  const u32 i = wgid() * NT + tid(), t = tokid();
  if (i >= n) return;
  const u32 pos = pos0 + t;
  const G float *at = (const G float *)((const G u8 *)a + (unsigned long)t * as);
  G float *bt = (G float *)((G u8 *)b + (unsigned long)t * bs);
  const float x0 = at[i];
  const float x1 = pos >= 1u ? (t >= 1u ? ((const G float *)((const G u8 *)a + (unsigned long)(t - 1u) * as))[i]
                                        : ring[i * 4u + ((pos - 1u) & 3u)])
                             : 0.0f;
  const float x2 = pos >= 2u ? (t >= 2u ? ((const G float *)((const G u8 *)a + (unsigned long)(t - 2u) * as))[i]
                                        : ring[i * 4u + ((pos - 2u) & 3u)])
                             : 0.0f;
  const float x3 = pos >= 3u ? (t >= 3u ? ((const G float *)((const G u8 *)a + (unsigned long)(t - 3u) * as))[i]
                                        : ring[i * 4u + ((pos - 3u) & 3u)])
                             : 0.0f;
  const G float *vw = v + (unsigned long)i * 4u;
  float w0 = vw[3], w1 = vw[2], w2 = vw[1], w3 = vw[0];
  if (c) {
    const u32 hd = n / nh, h = i / hd;
    const G float *ct = (const G float *)((const G u8 *)c + (unsigned long)t * cs) + (unsigned long)h * 4u;
    w0 += ct[0], w1 += ct[1], w2 += ct[2], w3 += ct[3];
  }
  const float y = x0 * w0 + x1 * w1 + x2 * w2 + x3 * w3;
  bt[i] = (x0 + y) * escale;
  if (T == 1u) ring[i * 4u + (pos & 3u)] = x0;
}

/* Inkling2 decode relative-position attention with per-head dynamic sink.
 * Handles both nsplit == 1 (zero part/count overhead) and nsplit > 1 flash-decoding over KV ring kv_len. */
KERNEL ie_rel_attn(const G float *q, const G kvt *kc, const G kvt *vc, const G float *R, const G float *rel_bias,
                   const G float *sink, G float *part, G float *out, u32 pos, u32 kv_len, u32 hd, u32 n_head, u32 n_kv,
                   u32 d_rel, u32 rel_extent, u32 win, u32 nsplit, u32 ch, G u32 *count) {
  static LDS float rel_m[8], rel_l[8], rel_o[8][256];
  static LDS u32 rel_last;
  const u32 h = wgid() / nsplit, s = wgid() % nsplit;
  const u32 kh = h / (n_head / n_kv), kvd = n_kv * hd;
  const u32 w = tid() >> 5, l = lane();
  const u32 extent_lim = (win > 0u && win < rel_extent) ? win : rel_extent;
  const float scale = 1.0f / __builtin_sqrtf((float)hd);
  const float sink_val = sink[h];

  float qv[8], acc[8];
  for (u32 j = 0; j < 8u; j++) {
    const u32 i = l + 32u * j;
    qv[j] = i < hd ? q[(unsigned long)h * hd + i] : 0.0f;
    acc[j] = 0.0f;
  }
  const float rv = (d_rel <= 32u && l < d_rel) ? R[(unsigned long)h * d_rel + l] : 0.0f;

  float m = -__builtin_inff(), sum = 0.0f;
  const u32 w0 = (win > 0u && pos + 1u > win) ? (pos + 1u - win) : 0u;
  const u32 p0 = w0 + s * ch;
  const u32 pend = pos + 1u;
  const u32 p1 = w0 + (s + 1u) * ch < pend ? w0 + (s + 1u) * ch : pend;
  for (u32 kp = p0 + w; kp < p1; kp += 8u) {
    const u32 kvp = kp % kv_len;
    kvrow_t k = KVROWP(kc, kvp, kh), v = KVROWP(vc, kvp, kh);
    float d = 0.0f;
    for (u32 j = 0; j < 8u; j++)
      if (l + 32u * j < hd) d += qv[j] * KVAT(k, l + 32u * j);
    d = wave_sum_all(d) * scale;
    const u32 dist = pos - kp;
    if (dist < extent_lim) {
      float rd = 0.0f;
      if (d_rel <= 32u) {
        const float rb = l < d_rel ? rel_bias[(unsigned long)dist * d_rel + l] : 0.0f;
        rd = wave_sum_all(rv * rb);
      } else {
        for (u32 j = l; j < d_rel; j += 32u) rd += R[(unsigned long)h * d_rel + j] * rel_bias[(unsigned long)dist * d_rel + j];
        rd = wave_sum_all(rd);
      }
      d += rd;
    }
    const float mn = __builtin_fmaxf(m, d), c = sum > 0.0f ? __builtin_expf(m - mn) : 0.0f, e = __builtin_expf(d - mn);
    sum = sum * c + e;
    for (u32 j = 0; j < 8u; j++)
      if (l + 32u * j < hd) acc[j] = acc[j] * c + e * KVAT(v, l + 32u * j);
    m = mn;
  }

  if (l == 0u) rel_m[w] = m, rel_l[w] = sum;
  for (u32 j = 0; j < 8u; j++)
    if (l + 32u * j < hd) rel_o[w][l + 32u * j] = acc[j];
  barrier();

  if (nsplit == 1u) {
    float M = sink_val;
    for (u32 x = 0; x < 8u; x++)
      if (rel_l[x] > 0.0f) M = __builtin_fmaxf(M, rel_m[x]);
    float L = __builtin_expf(sink_val - M);
    for (u32 x = 0; x < 8u; x++)
      if (rel_l[x] > 0.0f) L += rel_l[x] * __builtin_expf(rel_m[x] - M);
    if (tid() < hd) {
      float o = 0.0f;
      for (u32 x = 0; x < 8u; x++)
        if (rel_l[x] > 0.0f) o += rel_o[x][tid()] * __builtin_expf(rel_m[x] - M);
      out[(unsigned long)h * hd + tid()] = o / L;
    }
    return;
  }

  float M = -__builtin_inff();
  for (u32 x = 0; x < 8u; x++)
    if (rel_l[x] > 0.0f) M = __builtin_fmaxf(M, rel_m[x]);
  G float *pp = part + (unsigned long)(h * nsplit + s) * (hd + 2u);
  if (tid() < hd) {
    float o = 0.0f;
    for (u32 x = 0; x < 8u; x++)
      if (rel_l[x] > 0.0f) o += rel_o[x][tid()] * __builtin_expf(rel_m[x] - M);
    pp[2u + tid()] = o;
  }
  if (tid() == 0u) {
    float L = 0.0f;
    for (u32 x = 0; x < 8u; x++)
      if (rel_l[x] > 0.0f) L += rel_l[x] * __builtin_expf(rel_m[x] - M);
    pp[0] = M;
    pp[1] = L;
  }
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
  barrier();
  if (tid() == 0u) rel_last = __scoped_atomic_fetch_add(&count[h], 1u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE) == nsplit - 1u;
  barrier();
  if (!rel_last) return;
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");

  G float *ph = part + (unsigned long)h * nsplit * (hd + 2u);
  float mv = tid() == 0u ? sink_val : -__builtin_inff();
  for (u32 t = tid(); t < nsplit; t += NT)
    if (ph[t * (hd + 2u) + 1u] > 0.0f) mv = __builtin_fmaxf(mv, ph[t * (hd + 2u)]);
  const float M2 = wg_max(mv);
  float lv = 0.0f;
  for (u32 t = tid(); t < nsplit; t += NT) {
    const float lp = ph[t * (hd + 2u) + 1u];
    const float wt = lp > 0.0f ? __builtin_expf(ph[t * (hd + 2u)] - M2) : 0.0f;
    ph[t * (hd + 2u)] = wt;
    lv += lp * wt;
  }
  const float L2 = wg_sum(lv) + __builtin_expf(sink_val - M2);
  if (tid() < hd) {
    float o = 0.0f;
    for (u32 t = 0; t < nsplit; t++) o += ph[t * (hd + 2u) + 2u + tid()] * ph[t * (hd + 2u)];
    out[(unsigned long)h * hd + tid()] = o / L2;
  }
  if (tid() == 0u) count[h] = 0u;
}

/* Inkling2 tiled prefill relative-position attention (T > 1): grid ((T+7)/8, n_head, 1).
 * Cooperatively stages 12 K/V keys + up to 20 rel_bias rows into < 28 KiB LDS; zero extra global scratch. */
KERNEL ie_rel_attn_pf(const G float *q, const G kvt *kc, const G kvt *vc, const G float *R, const G float *rel_bias,
                      const G float *sink, G float *out, u32 pos0, u32 T, u32 kv_len, u32 hd, u32 n_head, u32 n_kv,
                      u32 d_rel, u32 rel_extent, u32 win, u32 qs, u32 rs, u32 ss, u32 os) {
  static LDS float pf_k[12][256];
  static LDS float pf_v[12][256];
  static LDS float pf_rb[20][32];
  if (hd > 256u) return;
  const u32 tb = wgid() * 8u, h = tokid(), kh = h / (n_head / n_kv), kvd = n_kv * hd;
  const u32 w = tid() >> 5, l = lane(), qt = tb + w;
  const u32 extent_lim = (win > 0u && win < rel_extent) ? win : rel_extent;
  const float scale = 1.0f / __builtin_sqrtf((float)hd);

  float qv[8], acc[8];
  const G float *rp = 0;
  float rv = 0.0f, m = -__builtin_inff(), sum = 1.0f;
  u32 qpos = 0u;
  if (qt < T) {
    const G float *qp = (const G float *)((const G u8 *)q + (unsigned long)qt * qs) + (unsigned long)h * hd;
    rp = (const G float *)((const G u8 *)R + (unsigned long)qt * rs) + (unsigned long)h * d_rel;
    const G float *sp = (const G float *)((const G u8 *)sink + (unsigned long)qt * ss);
    m = sp[h];
    qpos = pos0 + qt;
    if (d_rel <= 32u && l < d_rel) rv = rp[l];
    for (u32 j = 0; j < 8u; j++) {
      const u32 i = l + 32u * j;
      qv[j] = i < hd ? qp[i] : 0.0f;
      acc[j] = 0.0f;
    }
  } else {
    for (u32 j = 0; j < 8u; j++) qv[j] = 0.0f, acc[j] = 0.0f;
  }

  const u32 qpos_min = pos0 + tb;
  const u32 qpos_max = pos0 + (tb + 7u < T ? tb + 7u : T - 1u);
  const u32 k_start = (win > 0u && qpos_min + 1u > win) ? (qpos_min + 1u - win) : 0u;
  const u32 k_end = qpos_max;

  for (u32 kb = k_start; kb <= k_end; kb += 12u) {
    u32 len_t = k_end - kb + 1u;
    if (len_t > 12u) len_t = 12u;
    for (u32 kk = w; kk < len_t; kk += 8u) {
      const u32 kvp = (kb + kk) % kv_len;
      kvrow_t kr = KVROWP(kc, kvp, kh), vr = KVROWP(vc, kvp, kh);
      for (u32 j = 0; j < 8u; j++) {
        const u32 i = l + 32u * j;
        if (i < hd) pf_k[kk][i] = KVAT(kr, i), pf_v[kk][i] = KVAT(vr, i);
      }
    }
    const int d_min_s = (int)qpos_min - (int)(kb + len_t - 1u);
    const u32 d_base = d_min_s > 0 ? (u32)d_min_s : 0u;
    const u32 d_max = qpos_max - kb;
    if (d_rel <= 32u && d_base < extent_lim) {
      const u32 d_hi = d_max < extent_lim ? d_max : (extent_lim - 1u);
      const u32 nd = d_hi >= d_base ? (d_hi - d_base + 1u) : 0u;
      for (u32 dd = w; dd < nd; dd += 8u)
        if (l < d_rel) pf_rb[dd][l] = rel_bias[(unsigned long)(d_base + dd) * d_rel + l];
    }
    barrier();

    if (qt < T) {
      for (u32 kk = 0; kk < len_t; kk++) {
        const u32 kp = kb + kk;
        if (kp <= qpos && (win == 0u || qpos - kp < win)) {
          float dk = 0.0f;
          for (u32 j = 0; j < 8u; j++)
            if (l + 32u * j < hd) dk += qv[j] * pf_k[kk][l + 32u * j];
          dk = wave_sum_all(dk) * scale;
          const u32 dist = qpos - kp;
          if (dist < extent_lim) {
            float rd = 0.0f;
            if (d_rel <= 32u) rd = wave_sum_all(rv * (l < d_rel ? pf_rb[dist - d_base][l] : 0.0f));
            else {
              for (u32 j = l; j < d_rel; j += 32u) rd += rp[j] * rel_bias[(unsigned long)dist * d_rel + j];
              rd = wave_sum_all(rd);
            }
            dk += rd;
          }
          const float mn = __builtin_fmaxf(m, dk), c = __builtin_expf(m - mn), e = __builtin_expf(dk - mn);
          sum = sum * c + e;
          for (u32 j = 0; j < 8u; j++)
            if (l + 32u * j < hd) acc[j] = acc[j] * c + e * pf_v[kk][l + 32u * j];
          m = mn;
        }
      }
    }
    barrier();
  }

  if (qt < T) {
    G float *op = (G float *)((G u8 *)out + (unsigned long)qt * os) + (unsigned long)h * hd;
    const float inv = 1.0f / sum;
    for (u32 j = 0; j < 8u; j++)
      if (l + 32u * j < hd) op[l + 32u * j] = acc[j] * inv;
  }
}

/* Inkling2 SITU MoE activation: per slot (grid y = nh * T), input [g(n) | u(n)] at astr ->
 * out = (beta * tanh(g / beta)) * sigmoid(g) * (lbeta * tanh(u / lbeta)), quantized to q (qstr) and optional b (bstr). */
KERNEL ie_situ(const G float *a, G float *b, G u8 *q, u32 n, u32 astr, u32 bstr, u32 qstr, float beta, float lbeta) {
  const u32 i = wgid() * NT + tid();
  if (i >= n) return;
  a = TOKC(a, astr);
  const float g = a[i], u = a[n + i];
  const float gs = beta > 0.0f ? beta * ie_tanhf_s(g / beta) : g;
  const float us = lbeta > 0.0f ? lbeta * ie_tanhf_s(u / lbeta) : u;
  const float v = gs * sigmoidf(g) * us;
  if (b) TOK(b, bstr)[i] = v;
  if (q) quant_wave(v, i >> 5, TOK(q, qstr), n >> 5);
}

/* ---- Qwen4 Hyper-Connections (HC) and Engram/PLE kernels ---- */
static LDS float q4_red[8];

KERNEL ie_hc_init(const G float *a, G float *b, u32 n, u32 nh, u32 as, u32 bs) {
  const u32 i = wgid() * NT + tid();
  if (i >= nh * n) return;
  a = TOKC(a, as), b = TOK(b, bs);
  b[i] = a[i % n];
}

/* Grouped RMSNorm: grid (nh, T), block 256. Each workgroup normalizes stream s = wgid() of n floats. */
KERNEL ie_grmsnorm(const G float *a, const G float *w, G float *b, G u8 *qo, u32 n, u32 nh, float eps, u32 as, u32 bs, u32 qs) {
  const u32 s = wgid(), t0 = tid(), wid = t0 >> 5, l = lane();
  if (s >= nh) return;
  a = TOKC(a, as) + s * n;
  w = w + s * n;
  b = TOK(b, bs) + s * n;
  G u8 *qp = qo ? TOK(qo, qs) : (G u8 *)0;
  float ss = 0.0f;
  for (u32 j = t0; j < n; j += NT) {
    const float v = a[j];
    ss += v * v;
  }
  ss = wave_sum_all(ss);
  if (l == 0u) q4_red[wid] = ss;
  lbarrier();
  float tot = 0.0f;
  for (u32 k = 0; k < 8u; k++) tot += q4_red[k];
  const float r = 1.0f / __builtin_sqrtf(tot / (float)n + eps);
  const u32 nb_tot = (nh * n) >> 5;
  for (u32 j = t0; j < n; j += NT) {
    const float y = a[j] * r * w[j];
    b[j] = y;
    if (qp) quant_wave(y, (s * n + j) >> 5, qp, nb_tot);
  }
}

KERNEL ie_hc_silu(const G float *a, G float *b, G u8 *qo, u32 n, float escale, u32 as, u32 bs, u32 qs) {
  const u32 i = wgid() * NT + tid();
  if (i >= n) return;
  a = TOKC(a, as), b = TOK(b, bs);
  const float v = a[i] * escale;
  const float y = v / (1.0f + __builtin_expf(-v));
  b[i] = y;
  if (qo) quant_wave(y, i >> 5, TOK(qo, qs), n >> 5);
}

KERNEL ie_hc_mix(const G float *a, const G float *c, G float *b, G u8 *qo, u32 n, u32 nh, float escale, u32 as, u32 cs, u32 bs, u32 qs) {
  const u32 d = wgid() * NT + tid();
  if (d >= n) return;
  a = TOKC(a, as), c = TOKC(c, cs), b = TOK(b, bs);
  float acc = 0.0f;
  for (u32 s = 0; s < nh; s++) acc += a[s * n + d] * sigmoidf(c[s * n + d]);
  const float y = acc * escale;
  b[d] = y;
  if (qo) quant_wave(y, d >> 5, TOK(qo, qs), n >> 5);
}

KERNEL ie_hc_combine(const G float *a, const G float *c, const G float *inj, G float *b, u32 n, u32 nh, float escale,
                     u32 as, u32 cs, u32 is, u32 bs) {
  const u32 i = wgid() * NT + tid();
  if (i >= nh * n) return;
  a = TOKC(a, as), c = TOKC(c, cs), inj = TOKC(inj, is), b = TOK(b, bs);
  const u32 s = i / n, d = i % n;
  const float ws = 2.0f * sigmoidf(inj[s] * escale);
  b[i] = a[i] + c[d] * ws;
}

/* Qwen4 decode fused shared-expert SwiGLU + wdown Q8 GEMV (nb=16, sff=512) + scalar gate.
 * Bitwise identical to ie_swiglu + ie_gemv_q8q8 + ie_shexp_gate. */
static LDS u32 sh_xq[128];
static LDS float sh_xd[16];
static LDS float sh_red[8];
KERNEL ie_q4_shexp_down(const G float *gu, const G u32 *qw, const G f16 *qs, const G float *hn,
                        const G float *vg, G float *out, u32 rows, u32 sff, G unsigned long *pfc) {
  if (pfc && wgid() == 0u && tid() == 0u) __atomic_store_n(pfc, (unsigned long)qw, __ATOMIC_RELAXED);
  const u32 t0 = tid(), wid = t0 >> 5, l = lane();
  const u32 jb = l & 15u, hr = l >> 4, nb = 16u;
  const u32 wstep = ngroups_x() * 8u;
  const u32 w0_id = wgid() * 8u + wid;
  u32x4 pa0 = (u32x4)(0u), pa1 = (u32x4)(0u), pb0 = (u32x4)(0u), pb1 = (u32x4)(0u);
  float ps0 = 0.0f, ps1 = 0.0f;
  if (w0_id * 4u < rows) {
    const u32 r0 = w0_id * 4u + hr, r1 = r0 + 2u;
    const u32 rr0 = r0 < rows ? r0 : rows - 1u;
    const u32 rr1 = r1 < rows ? r1 : rows - 1u;
    const G u32 *wp0 = qw + ie_q8_dst_word(rr0, jb, 0u, nb);
    const G u32 *wp1 = qw + ie_q8_dst_word(rr1, jb, 0u, nb);
    pa0 = GX_WLD(wp0); pa1 = GX_WLD(wp0 + 4u);
    ps0 = (float)qs[ie_q8_dst_scale(rr0, jb, nb)];
    pb0 = GX_WLD(wp1); pb1 = GX_WLD(wp1 + 4u);
    ps1 = (float)qs[ie_q8_dst_scale(rr1, jb, nb)];
  }
  for (u32 base = 0u; base < sff; base += NT) {
    const u32 i = base + t0;
    const float g = gu[i], u = gu[sff + i];
    const float v = g / (1.0f + __builtin_expf(-g)) * u;
    const float amax = wave_max_pos(__builtin_fabsf(v));
    const float d = amax / 127.0f;
    const int qi = d != 0.0f ? (int)__builtin_roundf(v / d) : 0;
    const u32 blk = i >> 5;
    ((LDSP i8 *)sh_xq)[blk * 32u + l] = (i8)qi;
    if (l == 0u) sh_xd[blk] = d;
  }
  float dacc = 0.0f;
  for (u32 j = t0; j < rows; j += NT) dacc += hn[j] * vg[j];
  dacc = wave_sum_all(dacc);
  if (l == 0u) sh_red[wid] = dacc;
  lbarrier();
  float dot = 0.0f;
#pragma unroll
  for (u32 k = 0; k < 8u; k++) dot += sh_red[k];
  const float sg = sigmoidf(dot);
  {
#pragma clang fp contract(off)
    const LDSP u32 *ap = sh_xq + jb * 8u;
    const u32 av[8] = {ap[0], ap[1], ap[2], ap[3], ap[4], ap[5], ap[6], ap[7]};
    const float da = sh_xd[jb];
    const Mem am = {av};
    for (u32 wv = w0_id; wv * 4u < rows; wv += wstep) {
      const u32 r0 = wv * 4u + hr, r1 = r0 + 2u;
      u32x4 a0, a1, b0, b1;
      float s0, s1;
      if (wv == w0_id) {
        a0 = pa0; a1 = pa1; s0 = ps0 * da;
        b0 = pb0; b1 = pb1; s1 = ps1 * da;
      } else {
        const u32 rr0 = r0 < rows ? r0 : rows - 1u;
        const u32 rr1 = r1 < rows ? r1 : rows - 1u;
        const G u32 *wp0 = qw + ie_q8_dst_word(rr0, jb, 0u, nb);
        const G u32 *wp1 = qw + ie_q8_dst_word(rr1, jb, 0u, nb);
        a0 = GX_WLD(wp0); a1 = GX_WLD(wp0 + 4u);
        s0 = (float)qs[ie_q8_dst_scale(rr0, jb, nb)] * da;
        b0 = GX_WLD(wp1); b1 = GX_WLD(wp1 + 4u);
        s1 = (float)qs[ie_q8_dst_scale(rr1, jb, nb)] * da;
      }
      {
        const u32 wq[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
        const Mem qm = {wq};
        const int dp = (int)ie_q8q8_block(qm, 0u, am, 0u);
        float v = 0.0f + s0 * (float)dp;
        v += gx_xor(v, 8u);
        v += gx_xor(v, 4u);
        v += gx_xor(v, 2u);
        v += gx_xor(v, 1u);
        if (jb == 0u && r0 < rows) out[r0] = v * sg;
      }
      if (wv * 4u + 2u < rows) {
        const u32 wq[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};
        const Mem qm = {wq};
        const int dp = (int)ie_q8q8_block(qm, 0u, am, 0u);
        float v = 0.0f + s1 * (float)dp;
        v += gx_xor(v, 8u);
        v += gx_xor(v, 4u);
        v += gx_xor(v, 2u);
        v += gx_xor(v, 1u);
        if (jb == 0u && r1 < rows) out[r1] = v * sg;
      }
    }
  }
}



/* decode-mk: 2-stage cross-row GX_WLD prefetched shared-expert down (proven -0.082 ms/tok, 0-ULP BITWISE EXACT!). */
KERNEL ie_q4_shexp_down_x(const G float *gu, const G u32 *qw, const G f16 *qs, const G float *hn,
                          const G float *vg, G float *out, u32 rows, u32 sff, G unsigned long *pfc) {
  if (pfc && wgid() == 0u && tid() == 0u) __atomic_store_n(pfc, (unsigned long)qw, __ATOMIC_RELAXED);
  const u32 t0 = tid(), wid = t0 >> 5, l = lane();
  const u32 jb = l & 15u, hr = l >> 4, nb = 16u;
  const u32 wstep = ngroups_x() * 8u;
  const u32 w0_id = wgid() * 8u + wid;
  u32x4 a0 = (u32x4)(0u), a1 = (u32x4)(0u), b0 = (u32x4)(0u), b1 = (u32x4)(0u);
  f16 s0h = (f16)0.0f, s1h = (f16)0.0f;
  if (w0_id * 4u < rows) {
    const u32 r0 = w0_id * 4u + hr, r1 = r0 + 2u;
    const u32 rr0 = r0 < rows ? r0 : rows - 1u;
    const u32 rr1 = r1 < rows ? r1 : rows - 1u;
    const G u32 *wp0 = qw + ie_q8_dst_word(rr0, jb, 0u, nb);
    const G u32 *wp1 = qw + ie_q8_dst_word(rr1, jb, 0u, nb);
    a0 = GX_WLD(wp0); a1 = GX_WLD(wp0 + 4u); s0h = qs[ie_q8_dst_scale(rr0, jb, nb)];
    b0 = GX_WLD(wp1); b1 = GX_WLD(wp1 + 4u); s1h = qs[ie_q8_dst_scale(rr1, jb, nb)];
  }
  for (u32 base = 0u; base < sff; base += NT) {
    const u32 i = base + t0;
    const float g = gu[i], u = gu[sff + i];
    const float v = g / (1.0f + __builtin_expf(-g)) * u;
    const float amax = wave_max_pos(__builtin_fabsf(v));
    const float d = amax / 127.0f;
    const int qi = d != 0.0f ? (int)__builtin_roundf(v / d) : 0;
    const u32 blk = i >> 5;
    ((LDSP i8 *)sh_xq)[blk * 32u + l] = (i8)qi;
    if (l == 0u) sh_xd[blk] = d;
  }
  float dacc = 0.0f;
  for (u32 j = t0; j < rows; j += NT) dacc += hn[j] * vg[j];
  dacc = wave_sum_all(dacc);
  if (l == 0u) sh_red[wid] = dacc;
  lbarrier();
  float dot = 0.0f;
#pragma unroll
  for (u32 k = 0; k < 8u; k++) dot += sh_red[k];
  const float sg = sigmoidf(dot);
  {
#pragma clang fp contract(off)
    const LDSP u32 *ap = sh_xq + jb * 8u;
    const u32 av[8] = {ap[0], ap[1], ap[2], ap[3], ap[4], ap[5], ap[6], ap[7]};
    const float da = sh_xd[jb];
    const Mem am = {av};
    for (u32 wv = w0_id; wv * 4u < rows; wv += wstep) {
      const u32 wvn = wv + wstep;
      u32x4 na0 = (u32x4)(0u), na1 = (u32x4)(0u), nb0 = (u32x4)(0u), nb1 = (u32x4)(0u);
      f16 ns0h = (f16)0.0f, ns1h = (f16)0.0f;
      if (wvn * 4u < rows) {
        const u32 nr0 = wvn * 4u + hr, nr1 = nr0 + 2u;
        const u32 nrr0 = nr0 < rows ? nr0 : rows - 1u;
        const u32 nrr1 = nr1 < rows ? nr1 : rows - 1u;
        const G u32 *nwp0 = qw + ie_q8_dst_word(nrr0, jb, 0u, nb);
        const G u32 *nwp1 = qw + ie_q8_dst_word(nrr1, jb, 0u, nb);
        na0 = GX_WLD(nwp0); na1 = GX_WLD(nwp0 + 4u); ns0h = qs[ie_q8_dst_scale(nrr0, jb, nb)];
        nb0 = GX_WLD(nwp1); nb1 = GX_WLD(nwp1 + 4u); ns1h = qs[ie_q8_dst_scale(nrr1, jb, nb)];
      }
      const u32 r0 = wv * 4u + hr, r1 = r0 + 2u;
      const float s0 = (float)s0h * da, s1 = (float)s1h * da;
      {
        const u32 wq[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
        const Mem qm = {wq};
        const int dp = (int)ie_q8q8_block(qm, 0u, am, 0u);
        float v = 0.0f + s0 * (float)dp;
        v += gx_xor(v, 8u); v += gx_xor(v, 4u); v += gx_xor(v, 2u); v += gx_xor(v, 1u);
        if (jb == 0u && r0 < rows) out[r0] = v * sg;
      }
      if (wv * 4u + 2u < rows) {
        const u32 wq[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};
        const Mem qm = {wq};
        const int dp = (int)ie_q8q8_block(qm, 0u, am, 0u);
        float v = 0.0f + s1 * (float)dp;
        v += gx_xor(v, 8u); v += gx_xor(v, 4u); v += gx_xor(v, 2u); v += gx_xor(v, 1u);
        if (jb == 0u && r1 < rows) out[r1] = v * sg;
      }
      a0 = na0; a1 = na1; b0 = nb0; b1 = nb1; s0h = ns0h; s1h = ns1h;
    }
  }
}

/* Shared-expert scalar gate dot-only kernel for prefill fusion: grid ((T + 7) / 8, 1), block 256.
 * 1 wave per token, 0 LDS, 0 barriers, 128-bit float4 coalesced loads of hn; writes sg[tok] = sigmoid(dot(hn, v)). */

/* decode-mk: T=2..16 Fused Shared-Expert SwiGLU + Q8 + half-wave 4-row/hw Wdown (nb=16) + Gate (IE_SHEXP_XT=1).
 * Grid: ((rows + 63) / 64) = 32 WGs for rows=2048 (1 single pass!), 9,280 B LDS (w=16), ZERO cross-WG barriers!
 * Issues 8x GX_WLD + 4 f16 scales BEFORE shexp_dot & SwiGLU+Q8 -> hides BOTH behind 1.07 MB DRAM fetch!
 * 16-lane half-waves (hw=l>>4, b=l&15) give 100% lane utilization on nb=16. 0-ULP BITWISE EXACT! */
static LDS union {
  i8 b[16][512];   /* 8,192 B: [tok][blk * 32 + l] */
  u32x4 v[16][32]; /* 8,192 B: [tok][blk * 2 + 0/1], bank-free ds_load_b128 */
} shx_q __attribute__((aligned(16)));
static LDS float shx_da[16][16]; /* 1,024 B */
static LDS float shx_sg[16];     /*    64 B -> 9,280 B total */

KERNEL ie_q4_shexp_down_xt(const G u8 *gu, u32 gus, const G u32 *qw, const G f16 *qs,
                           const G u8 *hn, u32 hns, const G float *vg, G u8 *yo, u32 yos,
                           u32 rows, u32 T) {
#pragma clang fp contract(off)
  const u32 wv = tid() >> 5, l = lane(), hw = l >> 4, b = l & 15u;
  const u32 r0 = wgid() * 64u + wv * 8u + hw * 4u;
  const int has_r = r0 < rows;
  const u32 rr0 = has_r ? r0 : 0u;

  /* 1. Issue ALL 8 x GX_WLD (4 contiguous rows x 16 blocks = 2 KB/half-wave) + 4 f16 scales FIRST! */
  const G u32 *wp0 = qw + (unsigned long)(rr0 + 0u) * 128ul + (unsigned long)b * 8ul;
  const G u32 *wp1 = qw + (unsigned long)(rr0 + 1u) * 128ul + (unsigned long)b * 8ul;
  const G u32 *wp2 = qw + (unsigned long)(rr0 + 2u) * 128ul + (unsigned long)b * 8ul;
  const G u32 *wp3 = qw + (unsigned long)(rr0 + 3u) * 128ul + (unsigned long)b * 8ul;
  const u32x4 w00 = GX_WLD(wp0), w01 = GX_WLD(wp0 + 4u);
  const u32x4 w10 = GX_WLD(wp1), w11 = GX_WLD(wp1 + 4u);
  const u32x4 w20 = GX_WLD(wp2), w21 = GX_WLD(wp2 + 4u);
  const u32x4 w30 = GX_WLD(wp3), w31 = GX_WLD(wp3 + 4u);
  const f16 sh0 = qs[(unsigned long)(rr0 + 0u) * 16ul + b];
  const f16 sh1 = qs[(unsigned long)(rr0 + 1u) * 16ul + b];
  const f16 sh2 = qs[(unsigned long)(rr0 + 2u) * 16ul + b];
  const f16 sh3 = qs[(unsigned long)(rr0 + 3u) * 16ul + b];
  __builtin_amdgcn_sched_barrier(0);

  /* 2. Overlap shexp_dot (exact ie_shexp_dot f32x4 FMA) + SwiGLU + Q8 quant into 9.28 KB LDS! */
#pragma clang loop unroll(disable)
  for (u32 tok = wv; tok < T; tok += 8u) {
    /* 2a. Exact ie_shexp_dot: sg[tok] = sigmoid(dot(hn[tok], vg)) */
    const G float *cp = (const G float *)(hn + (unsigned long)tok * hns);
    float acc = 0.0f;
#pragma clang loop unroll(disable)
    for (u32 j = l * 4u; j < rows; j += 128u) {
      const f32x4 cv = *(const G f32x4 *)(cp + j);
      const f32x4 vv = *(const G f32x4 *)(vg + j);
      acc = __builtin_fmaf(cv.x, vv.x, acc);
      acc = __builtin_fmaf(cv.y, vv.y, acc);
      acc = __builtin_fmaf(cv.z, vv.z, acc);
      acc = __builtin_fmaf(cv.w, vv.w, acc);
    }
    acc = wave_sum_all(acc);
    if (l == 0u) shx_sg[tok] = sigmoidf(acc);

    /* 2b. Exact ie_swiglu + quant_wave over 16 blocks (512 elements) directly into shx_q & shx_da */
    const G float *gp = (const G float *)(gu + (unsigned long)tok * gus);
    const G float *up = gp + 512u;
#pragma clang loop unroll(disable)
    for (u32 blk = 0u; blk < 16u; blk++) {
      const u32 idx = blk * 32u + l;
      const float g = gp[idx], u = up[idx];
      const float v = g / (1.0f + __builtin_expf(-g)) * u;
      const float amax = wave_max_pos(__builtin_fabsf(v));
      const float d = amax / 127.0f;
      const int qi = d != 0.0f ? (int)__builtin_roundf(v / d) : 0;
      shx_q.b[tok][idx] = (i8)qi;
      if (l == 0u) shx_da[tok][blk] = d;
    }
  }
  lbarrier();

  /* 3. Half-wave 4-row/hw dot4 + register-only half_tree_f + gate scale + coalesced f32x4 store! */
  if (has_r) {
    const float sw0 = (float)sh0, sw1 = (float)sh1, sw2 = (float)sh2, sw3 = (float)sh3;
#pragma clang loop unroll(disable)
    for (u32 t = 0u; t < T; t++) {
      const u32x4 a0 = shx_q.v[t][b * 2u], a1 = shx_q.v[t][b * 2u + 1u];
      const float da = shx_da[t][b];
      const float sg = shx_sg[t];
      u32 d0 = ie_dot4_ss(0u, w00.x, a0.x), d1 = ie_dot4_ss(0u, w10.x, a0.x);
      u32 d2 = ie_dot4_ss(0u, w20.x, a0.x), d3 = ie_dot4_ss(0u, w30.x, a0.x);
      d0 = ie_dot4_ss(d0, w00.y, a0.y); d1 = ie_dot4_ss(d1, w10.y, a0.y);
      d2 = ie_dot4_ss(d2, w20.y, a0.y); d3 = ie_dot4_ss(d3, w30.y, a0.y);
      d0 = ie_dot4_ss(d0, w00.z, a0.z); d1 = ie_dot4_ss(d1, w10.z, a0.z);
      d2 = ie_dot4_ss(d2, w20.z, a0.z); d3 = ie_dot4_ss(d3, w30.z, a0.z);
      d0 = ie_dot4_ss(d0, w00.w, a0.w); d1 = ie_dot4_ss(d1, w10.w, a0.w);
      d2 = ie_dot4_ss(d2, w20.w, a0.w); d3 = ie_dot4_ss(d3, w30.w, a0.w);
      d0 = ie_dot4_ss(d0, w01.x, a1.x); d1 = ie_dot4_ss(d1, w11.x, a1.x);
      d2 = ie_dot4_ss(d2, w21.x, a1.x); d3 = ie_dot4_ss(d3, w31.x, a1.x);
      d0 = ie_dot4_ss(d0, w01.y, a1.y); d1 = ie_dot4_ss(d1, w11.y, a1.y);
      d2 = ie_dot4_ss(d2, w21.y, a1.y); d3 = ie_dot4_ss(d3, w31.y, a1.y);
      d0 = ie_dot4_ss(d0, w01.z, a1.z); d1 = ie_dot4_ss(d1, w11.z, a1.z);
      d2 = ie_dot4_ss(d2, w21.z, a1.z); d3 = ie_dot4_ss(d3, w31.z, a1.z);
      d0 = ie_dot4_ss(d0, w01.w, a1.w); d1 = ie_dot4_ss(d1, w11.w, a1.w);
      d2 = ie_dot4_ss(d2, w21.w, a1.w); d3 = ie_dot4_ss(d3, w31.w, a1.w);
      const float s0 = half_tree_f((sw0 * da) * (float)(int)d0) * sg;
      const float s1 = half_tree_f((sw1 * da) * (float)(int)d1) * sg;
      const float s2 = half_tree_f((sw2 * da) * (float)(int)d2) * sg;
      const float s3 = half_tree_f((sw3 * da) * (float)(int)d3) * sg;
      if (b == 0u) {
        G float *out = (G float *)(yo + (unsigned long)t * yos) + r0;
        *(G f32x4 *)out = (f32x4){s0, s1, s2, s3};
      }
    }
  }
}

KERNEL ie_shexp_dot(const G float *c, const G float *v, G float *sg_out, u32 n, u32 cs, u32 T) {
  const u32 w = tid() >> 5, l = lane(), tok = wgid() * 8u + w;
  if (tok >= T) return;
  const G float *cp = (const G float *)((const G u8 *)c + (unsigned long)tok * cs);
  float acc = 0.0f;
  for (u32 j = l * 4u; j < n; j += 128u) {
    const f32x4 cv = *(const G f32x4 *)(cp + j);
    const f32x4 vv = *(const G f32x4 *)(v + j);
    acc = __builtin_fmaf(cv.x, vv.x, acc);
    acc = __builtin_fmaf(cv.y, vv.y, acc);
    acc = __builtin_fmaf(cv.z, vv.z, acc);
    acc = __builtin_fmaf(cv.w, vv.w, acc);
  }
  acc = wave_sum_all(acc);
  if (l == 0u) sg_out[tok] = sigmoidf(acc);
}

/* High-MLP shared-expert dot product: 4 tokens/wave, 4x unrolled NT f32x4 loads of hn, v reused 4x.
 * Grid ((T + 31) / 32, 1), block 256 (32 tokens/WG). 0 LDS, 0 barriers. */
KERNEL ie_shexp_dot_v2(const G float *c, const G float *v, G float *sg_out, u32 n, u32 cs, u32 T) {
  const u32 w = tid() >> 5, l = lane(), tok0 = wgid() * 32u + w * 4u;
  if (tok0 >= T) return;
  const u32 t0 = tok0;
  const u32 t1 = tok0 + 1u < T ? tok0 + 1u : tok0;
  const u32 t2 = tok0 + 2u < T ? tok0 + 2u : tok0;
  const u32 t3 = tok0 + 3u < T ? tok0 + 3u : tok0;
  const G float *p0 = (const G float *)((const G u8 *)c + (unsigned long)t0 * cs);
  const G float *p1 = (const G float *)((const G u8 *)c + (unsigned long)t1 * cs);
  const G float *p2 = (const G float *)((const G u8 *)c + (unsigned long)t2 * cs);
  const G float *p3 = (const G float *)((const G u8 *)c + (unsigned long)t3 * cs);
  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
  u32 j = l * 4u;
#define SD_FMA4(acc_, cv_, vv_)                                                                              \
  acc_ = __builtin_fmaf((cv_).x, (vv_).x,                                                                    \
                        __builtin_fmaf((cv_).y, (vv_).y,                                                     \
                                       __builtin_fmaf((cv_).z, (vv_).z, __builtin_fmaf((cv_).w, (vv_).w, acc_))))
  for (; j + 384u < n; j += 512u) {
    const f32x4 vv0 = *(const G f32x4 *)(v + j);
    const f32x4 vv1 = *(const G f32x4 *)(v + j + 128u);
    const f32x4 vv2 = *(const G f32x4 *)(v + j + 256u);
    const f32x4 vv3 = *(const G f32x4 *)(v + j + 384u);
    const f32x4 c00 = __builtin_nontemporal_load((const G f32x4 *)(p0 + j));
    const f32x4 c10 = __builtin_nontemporal_load((const G f32x4 *)(p1 + j));
    const f32x4 c20 = __builtin_nontemporal_load((const G f32x4 *)(p2 + j));
    const f32x4 c30 = __builtin_nontemporal_load((const G f32x4 *)(p3 + j));
    const f32x4 c01 = __builtin_nontemporal_load((const G f32x4 *)(p0 + j + 128u));
    const f32x4 c11 = __builtin_nontemporal_load((const G f32x4 *)(p1 + j + 128u));
    const f32x4 c21 = __builtin_nontemporal_load((const G f32x4 *)(p2 + j + 128u));
    const f32x4 c31 = __builtin_nontemporal_load((const G f32x4 *)(p3 + j + 128u));
    const f32x4 c02 = __builtin_nontemporal_load((const G f32x4 *)(p0 + j + 256u));
    const f32x4 c12 = __builtin_nontemporal_load((const G f32x4 *)(p1 + j + 256u));
    const f32x4 c22 = __builtin_nontemporal_load((const G f32x4 *)(p2 + j + 256u));
    const f32x4 c32 = __builtin_nontemporal_load((const G f32x4 *)(p3 + j + 256u));
    const f32x4 c03 = __builtin_nontemporal_load((const G f32x4 *)(p0 + j + 384u));
    const f32x4 c13 = __builtin_nontemporal_load((const G f32x4 *)(p1 + j + 384u));
    const f32x4 c23 = __builtin_nontemporal_load((const G f32x4 *)(p2 + j + 384u));
    const f32x4 c33 = __builtin_nontemporal_load((const G f32x4 *)(p3 + j + 384u));
    SD_FMA4(a0, c00, vv0); SD_FMA4(a1, c10, vv0); SD_FMA4(a2, c20, vv0); SD_FMA4(a3, c30, vv0);
    SD_FMA4(a0, c01, vv1); SD_FMA4(a1, c11, vv1); SD_FMA4(a2, c21, vv1); SD_FMA4(a3, c31, vv1);
    SD_FMA4(a0, c02, vv2); SD_FMA4(a1, c12, vv2); SD_FMA4(a2, c22, vv2); SD_FMA4(a3, c32, vv2);
    SD_FMA4(a0, c03, vv3); SD_FMA4(a1, c13, vv3); SD_FMA4(a2, c23, vv3); SD_FMA4(a3, c33, vv3);
  }
  for (; j < n; j += 128u) {
    const f32x4 vv = *(const G f32x4 *)(v + j);
    const f32x4 c0 = __builtin_nontemporal_load((const G f32x4 *)(p0 + j));
    const f32x4 c1 = __builtin_nontemporal_load((const G f32x4 *)(p1 + j));
    const f32x4 c2 = __builtin_nontemporal_load((const G f32x4 *)(p2 + j));
    const f32x4 c3 = __builtin_nontemporal_load((const G f32x4 *)(p3 + j));
    SD_FMA4(a0, c0, vv); SD_FMA4(a1, c1, vv); SD_FMA4(a2, c2, vv); SD_FMA4(a3, c3, vv);
  }
#undef SD_FMA4
  a0 = wave_sum_all(a0);
  a1 = wave_sum_all(a1);
  a2 = wave_sum_all(a2);
  a3 = wave_sum_all(a3);
  if (l == 0u) {
    sg_out[tok0] = sigmoidf(a0);
    if (tok0 + 1u < T) sg_out[tok0 + 1u] = sigmoidf(a1);
    if (tok0 + 2u < T) sg_out[tok0 + 2u] = sigmoidf(a2);
    if (tok0 + 3u < T) sg_out[tok0 + 3u] = sigmoidf(a3);
  }
}

/* Shared expert scalar gate: grid (1, T), block 256. */
KERNEL ie_shexp_gate(const G float *a, const G float *c, const G float *v, G float *b, u32 n, u32 as, u32 cs, u32 bs) {
  const u32 t0 = tid(), wid = t0 >> 5, l = lane();
  a = TOKC(a, as), c = TOKC(c, cs), b = TOK(b, bs);
  float acc = 0.0f;
  for (u32 j = t0; j < n; j += NT) acc += c[j] * v[j];
  acc = wave_sum_all(acc);
  if (l == 0u) q4_red[wid] = acc;
  lbarrier();
  float dot = 0.0f;
  for (u32 k = 0; k < 8u; k++) dot += q4_red[k];
  const float sg = sigmoidf(dot);
  for (u32 j = t0; j < n; j += NT) b[j] = a[j] * sg;
}

/* Qwen4 HC blocks of one token (decode), fused: ie_hc_norm = [ie_hc_combine] + ie_grmsnorm (before the w_down
 * GEMV), ie_hc_post = ie_hc_silu + the w_up GEMV + ie_hc_mix. Every value uses the arithmetic of the separate
 * kernels in the same order (the GEMV rows summed as ie_gemv_q8q8 sums them), so the results are bitwise theirs. */
static LDS u32 hc_xq[64];  /* ie_hc_post: the Q8 values of silu(lo) (int8, four per word) */
static LDS float hc_xd[8]; /* their block scales */
static LDS float hc_mx[32];

/* quant_wave into hc_xq / hc_xd (block b; the asum is not needed: both GEMV operands are signed) */
static inline void hc_quant_lds(float v, u32 b) {
  const u32 j = lane();
  const float amax = wave_max_pos(__builtin_fabsf(v));
  const float d = amax / 127.0f;
  const int qi = d != 0.0f ? (int)__builtin_roundf(v / d) : 0;
  ((LDSP i8 *)hc_xq)[b * 32u + j] = (i8)qi;
  if (j == 0u) hc_xd[b] = d;
}

/* Grid HC_NH (workgroup s: stream s), block 256, T = 1; the Qwen4 shape, HC_NH = 4 streams of HC_N = 2048.
 * [ie_hc_combine] + ie_grmsnorm in one launch: c != NULL: res_next = a + c * 2 sigmoid(inj[s] * escale) first;
 * c == NULL: a is the residual. Then xn = rmsnorm(stream) * nw and its Q8 copy xq (the input of the w_down GEMV),
 * with the arithmetic of the two kernels in the same order, so bitwise their results. */
#define HC_NH 4u
#define HC_N 2048u
static inline __attribute__((always_inline)) void hc_norm_body(const G float *a, const G float *c, const G float *inj,
                                                               float escale, G float *res_next, const G float *nw,
                                                               G float *xn, G u8 *xq, float eps) {
  const u32 s = wgid(), t0 = tid(), wid = t0 >> 5, l = lane();
  const u32 kn = HC_N / NT, nbt = (HC_NH * HC_N) >> 5;
  const float ws = c ? 2.0f * sigmoidf(inj[s] * escale) : 0.0f;
  float v[HC_N / NT], wv[HC_N / NT];
  float ss = 0.0f;
#pragma unroll
  for (u32 k = 0; k < kn; k++) {
    const u32 j = s * HC_N + t0 + k * NT;
    v[k] = c ? a[j] + c[t0 + k * NT] * ws : a[j];
    wv[k] = nw[j];
    ss += v[k] * v[k];
  }
  ss = wave_sum_all(ss);
  if (l == 0u) q4_red[wid] = ss;
  lbarrier();
  float tot = 0.0f;
#pragma unroll
  for (u32 k = 0; k < 8u; k++) tot += q4_red[k];
  const float r = 1.0f / __builtin_sqrtf(tot / (float)HC_N + eps);
#pragma unroll
  for (u32 k = 0; k < kn; k++) {
    const u32 j = s * HC_N + t0 + k * NT;
    const float y = v[k] * r * wv[k];
    if (c) res_next[j] = v[k];
    xn[j] = y;
    quant_wave(y, j >> 5, xq, nbt);
  }
}
/* Fused Qwen4 decode ie_hc_norm + w_down ie_gemv_q8q8_x (grid = 20 WGs <= 1/CU, bitwise exact).
 * WGs 0..3 compute hc_norm_body for the 4 streams, release-fence + atomic-add cnt[0]; all WGs
 * acquire-wait for cnt[0] == 4, run exact ie_gemv_q8q8_x over w_down, and last WG resets cnt[0]. */
KERNEL ie_hc_norm_down(const G float *a, const G float *c, const G float *inj, float escale, G float *res_next,
                       const G float *nw, G float *xn, G u8 *xq, float eps,
                       const G u32 *qw, const G f16 *qs, G float *y, u32 rows, u32 nb,
                       G u32 *cnt, G unsigned long *pfc) {
  if (pfc && wgid() == 0u && tid() == 0u) __atomic_store_n(pfc, (unsigned long)qw, __ATOMIC_RELAXED);
  if (wgid() < HC_NH) {
    hc_norm_body(a, c, inj, escale, res_next, nw, xn, xq, eps);
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
    barrier();
    if (tid() == 0u) __scoped_atomic_fetch_add(&cnt[0], 1u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
  }
  if (tid() == 0u) {
    while (__scoped_atomic_load_n(&cnt[0], __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE) < HC_NH)
      __builtin_amdgcn_s_sleep(1);
  }
  barrier();
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
  {
#pragma clang fp contract(off)
    const u32 lpr = 32u / GX_R, l = lane(), p = l % lpr;
    const G u32 *aw = (const G u32 *)xq;
    const G float *da = (const G float *)(xq + 32u * nb);
    const u32 nt = (nb + 31u) >> 5;
    const u32 wstep = ngroups_x() * 8u;
    for (u32 wv = wgid() * 8u + (tid() >> 5); wv * GX_R < rows; wv += wstep) {
      const u32 r = wv * GX_R + l / lpr, rr = r < rows ? r : rows - 1u;
      float acc[GX_R];
#pragma unroll
      for (u32 j = 0; j < GX_R; j++) acc[j] = 0.0f;
      for (u32 t0 = 0; t0 < nt; t0 += GX_U / GX_R) {
        u32x4 w0[GX_U], w1[GX_U], a0[GX_U], a1[GX_U];
        float sc[GX_U];
        int ok[GX_U];
#pragma unroll
        for (u32 k = 0; k < GX_U; k++) {
          const u32 b = p + lpr * (k % GX_R) + 32u * (t0 + k / GX_R);
          ok[k] = b < nb;
          const u32 bb = ok[k] ? b : p;
          const G u32 *wp = qw + ie_q8_dst_word(rr, bb, 0u, nb);
          w0[k] = GX_WLD(wp);
          w1[k] = GX_WLD(wp + 4u);
          a0[k] = *(const G u32x4 *)(aw + bb * 8u);
          a1[k] = *(const G u32x4 *)(aw + bb * 8u + 4u);
          sc[k] = (float)qs[ie_q8_dst_scale(rr, bb, nb)] * da[bb];
        }
#pragma unroll
        for (u32 k = 0; k < GX_U; k++) {
          const u32 wq[8] = {w0[k].x, w0[k].y, w0[k].z, w0[k].w, w1[k].x, w1[k].y, w1[k].z, w1[k].w};
          const u32 av[8] = {a0[k].x, a0[k].y, a0[k].z, a0[k].w, a1[k].x, a1[k].y, a1[k].z, a1[k].w};
          const Mem qm = {wq}, am = {av};
          const int dot = (int)ie_q8q8_block(qm, 0u, am, 0u);
          if (ok[k]) acc[k % GX_R] = acc[k % GX_R] + sc[k] * (float)dot;
        }
      }
      float v;
      if (GX_R == 1u) v = wave_tree_f(acc[0]);
      else {
        v = GX_R == 2u ? acc[0] + acc[GX_R - 1u] : (acc[0] + acc[GX_R / 2u]) + (acc[1] + acc[GX_R - 1u]);
        for (u32 m = lpr >> 1; m >= 1u; m >>= 1) v += gx_xor(v, m);
      }
      if (p == 0u && r < rows) y[r] = v;
    }
  }
  if (moe_arrive(&cnt[1], ngroups_x()) && tid() == 0u) cnt[0] = 0u;
}

/* decode-mk: Vectorized f32x4 hc_norm + overlapped w_down preload (proven -0.085 ms/tok bitwise exact at WG=20!). */
KERNEL ie_hc_norm_down_x(const G float *a, const G float *c, const G float *inj, float escale, G float *res_next,
                         const G float *nw, G float *xn, G u8 *xq, float eps,
                         const G u32 *qw, const G f16 *qs, G float *y, u32 rows, u32 nb,
                         G u32 *cnt, G unsigned long *pfc) {
  if (pfc && wgid() == 0u && tid() == 0u) __atomic_store_n(pfc, (unsigned long)qw, __ATOMIC_RELAXED);
  const u32 g = wgid(), t0_id = tid(), wid = t0_id >> 5, l = lane();
  u32x4 pw0[GX_U], pw1[GX_U];
  f16 pqs[GX_U];
  int has_pre = 0;
  if (g < HC_NH) {
    const u32 nbt = (HC_NH * HC_N) >> 5;
    const float ws = c ? 2.0f * sigmoidf(inj[g] * escale) : 0.0f;
    f32x4 v0, v1, w0, w1;
    const u32 base0 = g * HC_N + t0_id * 4u, base1 = base0 + NT * 4u;
    const f32x4 a0 = *(const G f32x4 *)(a + base0);
    const f32x4 a1 = *(const G f32x4 *)(a + base1);
    w0 = *(const G f32x4 *)(nw + base0);
    w1 = *(const G f32x4 *)(nw + base1);
    if (c) {
      const f32x4 c0 = *(const G f32x4 *)(c + t0_id * 4u);
      const f32x4 c1 = *(const G f32x4 *)(c + t0_id * 4u + NT * 4u);
      v0 = a0 + c0 * ws;
      v1 = a1 + c1 * ws;
    } else {
      v0 = a0; v1 = a1;
    }
    float ss = (v0.x * v0.x + v0.y * v0.y) + (v0.z * v0.z + v0.w * v0.w) +
               (v1.x * v1.x + v1.y * v1.y) + (v1.z * v1.z + v1.w * v1.w);
    ss = wave_sum_all(ss);
    if (l == 0u) q4_red[wid] = ss;
    lbarrier();
    float tot = 0.0f;
#pragma unroll
    for (u32 k = 0; k < 8u; k++) tot += q4_red[k];
    const float r = 1.0f / __builtin_sqrtf(tot / (float)HC_N + eps);
    if (c) {
      *(G f32x4 *)(res_next + base0) = v0;
      *(G f32x4 *)(res_next + base1) = v1;
    }
    const f32x4 y0 = v0 * r * w0;
    const f32x4 y1 = v1 * r * w1;
    *(G f32x4 *)(xn + base0) = y0;
    *(G f32x4 *)(xn + base1) = y1;
    for (u32 half = 0u; half < 2u; half++) {
      const f32x4 yv = half == 0u ? y0 : y1;
      const u32 base = half == 0u ? base0 : base1;
      float mx = __builtin_fmaxf(__builtin_fmaxf(__builtin_fabsf(yv.x), __builtin_fabsf(yv.y)),
                                 __builtin_fmaxf(__builtin_fabsf(yv.z), __builtin_fabsf(yv.w)));
      mx = __builtin_fmaxf(mx, shfl_xor_f(mx, 4u));
      mx = __builtin_fmaxf(mx, shfl_xor_f(mx, 2u));
      mx = __builtin_fmaxf(mx, shfl_xor_f(mx, 1u));
      const float d = mx / 127.0f;
      const int q0 = d != 0.0f ? (int)__builtin_roundf(yv.x / d) : 0;
      const int q1 = d != 0.0f ? (int)__builtin_roundf(yv.y / d) : 0;
      const int q2 = d != 0.0f ? (int)__builtin_roundf(yv.z / d) : 0;
      const int q3 = d != 0.0f ? (int)__builtin_roundf(yv.w / d) : 0;
      const u32 pk = ((u32)(u8)(i8)q0) | (((u32)(u8)(i8)q1) << 8) |
                     (((u32)(u8)(i8)q2) << 16) | (((u32)(u8)(i8)q3) << 24);
      ((G u32 *)xq)[base >> 2] = pk;
      if ((l & 7u) == 0u) ((G float *)(xq + 32u * nbt))[base >> 5] = d;
    }
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
    barrier();
    if (t0_id == 0u) __scoped_atomic_fetch_add(&cnt[0], 1u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
  } else {
    const u32 wv0 = g * 8u + wid;
    if (wv0 * GX_R < rows) {
      const u32 lpr = 32u / GX_R, p = l % lpr;
      const u32 r = wv0 * GX_R + l / lpr, rr = r < rows ? r : rows - 1u;
#pragma unroll
      for (u32 k = 0; k < GX_U; k++) {
        const u32 b = p + lpr * (k % GX_R) + 32u * (k / GX_R);
        const u32 bb = b < nb ? b : p;
        const G u32 *wp = qw + ie_q8_dst_word(rr, bb, 0u, nb);
        pw0[k] = GX_WLD(wp);
        pw1[k] = GX_WLD(wp + 4u);
        pqs[k] = qs[ie_q8_dst_scale(rr, bb, nb)];
      }
      has_pre = 1;
    }
  }
  if (t0_id == 0u) {
    while (__scoped_atomic_load_n(&cnt[0], __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE) < HC_NH)
      __builtin_amdgcn_s_sleep(1);
  }
  barrier();
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
  {
#pragma clang fp contract(off)
    const u32 lpr = 32u / GX_R, p = l % lpr;
    const G u32 *aw = (const G u32 *)xq;
    const G float *da = (const G float *)(xq + 32u * nb);
    const u32 nt = (nb + 31u) >> 5;
    const u32 wstep = ngroups_x() * 8u;
    const u32 wv0 = g * 8u + wid;
    if (has_pre) {
      const u32 r = wv0 * GX_R + l / lpr, rr = r < rows ? r : rows - 1u;
      float acc[GX_R];
#pragma unroll
      for (u32 j = 0; j < GX_R; j++) acc[j] = 0.0f;
      {
        u32x4 a0[GX_U], a1[GX_U];
        float sc[GX_U];
        int ok[GX_U];
#pragma unroll
        for (u32 k = 0; k < GX_U; k++) {
          const u32 b = p + lpr * (k % GX_R) + 32u * (k / GX_R);
          ok[k] = b < nb;
          const u32 bb = ok[k] ? b : p;
          a0[k] = *(const G u32x4 *)(aw + bb * 8u);
          a1[k] = *(const G u32x4 *)(aw + bb * 8u + 4u);
          sc[k] = (float)pqs[k] * da[bb];
        }
#pragma unroll
        for (u32 k = 0; k < GX_U; k++) {
          const u32 wq[8] = {pw0[k].x, pw0[k].y, pw0[k].z, pw0[k].w, pw1[k].x, pw1[k].y, pw1[k].z, pw1[k].w};
          const u32 av[8] = {a0[k].x, a0[k].y, a0[k].z, a0[k].w, a1[k].x, a1[k].y, a1[k].z, a1[k].w};
          const Mem qm = {wq}, am = {av};
          const int dot = (int)ie_q8q8_block(qm, 0u, am, 0u);
          if (ok[k]) acc[k % GX_R] = acc[k % GX_R] + sc[k] * (float)dot;
        }
      }
      for (u32 t0 = GX_U / GX_R; t0 < nt; t0 += GX_U / GX_R) {
        u32x4 w0[GX_U], w1[GX_U], a0[GX_U], a1[GX_U];
        float sc[GX_U];
        int ok[GX_U];
#pragma unroll
        for (u32 k = 0; k < GX_U; k++) {
          const u32 b = p + lpr * (k % GX_R) + 32u * (t0 + k / GX_R);
          ok[k] = b < nb;
          const u32 bb = ok[k] ? b : p;
          const G u32 *wp = qw + ie_q8_dst_word(rr, bb, 0u, nb);
          w0[k] = GX_WLD(wp); w1[k] = GX_WLD(wp + 4u);
          sc[k] = (float)qs[ie_q8_dst_scale(rr, bb, nb)] * da[bb];
          a0[k] = *(const G u32x4 *)(aw + bb * 8u);
          a1[k] = *(const G u32x4 *)(aw + bb * 8u + 4u);
        }
#pragma unroll
        for (u32 k = 0; k < GX_U; k++) {
          const u32 wq[8] = {w0[k].x, w0[k].y, w0[k].z, w0[k].w, w1[k].x, w1[k].y, w1[k].z, w1[k].w};
          const u32 av[8] = {a0[k].x, a0[k].y, a0[k].z, a0[k].w, a1[k].x, a1[k].y, a1[k].z, a1[k].w};
          const Mem qm = {wq}, am = {av};
          const int dot = (int)ie_q8q8_block(qm, 0u, am, 0u);
          if (ok[k]) acc[k % GX_R] = acc[k % GX_R] + sc[k] * (float)dot;
        }
      }
      float v;
      if (GX_R == 1u) v = wave_tree_f(acc[0]);
      else {
        v = GX_R == 2u ? acc[0] + acc[GX_R - 1u] : (acc[0] + acc[GX_R / 2u]) + (acc[1] + acc[GX_R - 1u]);
        for (u32 m = lpr >> 1; m >= 1u; m >>= 1) v += gx_xor(v, m);
      }
      if (p == 0u && r < rows) y[r] = v;
    }
    for (u32 wv = has_pre ? wv0 + wstep : wv0; wv * GX_R < rows; wv += wstep) {
      const u32 r = wv * GX_R + l / lpr, rr = r < rows ? r : rows - 1u;
      float acc[GX_R];
#pragma unroll
      for (u32 j = 0; j < GX_R; j++) acc[j] = 0.0f;
      for (u32 t0 = 0u; t0 < nt; t0 += GX_U / GX_R) {
        u32x4 w0[GX_U], w1[GX_U], a0[GX_U], a1[GX_U];
        float sc[GX_U];
        int ok[GX_U];
#pragma unroll
        for (u32 k = 0; k < GX_U; k++) {
          const u32 b = p + lpr * (k % GX_R) + 32u * (t0 + k / GX_R);
          ok[k] = b < nb;
          const u32 bb = ok[k] ? b : p;
          const G u32 *wp = qw + ie_q8_dst_word(rr, bb, 0u, nb);
          w0[k] = GX_WLD(wp); w1[k] = GX_WLD(wp + 4u);
          sc[k] = (float)qs[ie_q8_dst_scale(rr, bb, nb)] * da[bb];
          a0[k] = *(const G u32x4 *)(aw + bb * 8u);
          a1[k] = *(const G u32x4 *)(aw + bb * 8u + 4u);
        }
#pragma unroll
        for (u32 k = 0; k < GX_U; k++) {
          const u32 wq[8] = {w0[k].x, w0[k].y, w0[k].z, w0[k].w, w1[k].x, w1[k].y, w1[k].z, w1[k].w};
          const u32 av[8] = {a0[k].x, a0[k].y, a0[k].z, a0[k].w, a1[k].x, a1[k].y, a1[k].z, a1[k].w};
          const Mem qm = {wq}, am = {av};
          const int dot = (int)ie_q8q8_block(qm, 0u, am, 0u);
          if (ok[k]) acc[k % GX_R] = acc[k % GX_R] + sc[k] * (float)dot;
        }
      }
      float v;
      if (GX_R == 1u) v = wave_tree_f(acc[0]);
      else {
        v = GX_R == 2u ? acc[0] + acc[GX_R - 1u] : (acc[0] + acc[GX_R / 2u]) + (acc[1] + acc[GX_R - 1u]);
        for (u32 m = lpr >> 1; m >= 1u; m >>= 1) v += gx_xor(v, m);
      }
      if (p == 0u && r < rows) y[r] = v;
    }
  }
  if (moe_arrive(&cnt[1], ngroups_x()) && t0_id == 0u) cnt[0] = 0u;
}

KERNEL ie_hc_norm(const G float *a, const G float *c, const G float *inj, float escale, G float *res_next,
                  const G float *nw, G float *xn, G u8 *xq, float eps) {
  hc_norm_body(a, c, inj, escale, res_next, nw, xn, xq, eps);
}
/* ie_hc_norm for a prompt chunk: grid (HC_NH, T), token t = grid y, its rows as .. qs bytes apart (the strides of
 * the batched ie_hc_combine and ie_grmsnorm, whose results these are bitwise) */
KERNEL ie_hc_norm_t(const G float *a, const G float *c, const G float *inj, float escale, G float *res_next,
                    const G float *nw, G float *xn, G u8 *xq, float eps, u32 as, u32 cs, u32 is, u32 rs, u32 xs, u32 qs) {
  hc_norm_body(TOKC(a, as), c ? TOKC(c, cs) : c, TOKC(inj, is), escale, TOK(res_next, rs), nw, TOK(xn, xs), TOK(xq, qs),
               eps);
}

/* ie_hc_norm_rn_t: ie_hc_norm_t without the 134 MB xn float write; stores only the 4 inv-rms floats per token in
 * xn[0..3] so ie_hc_upmix_rn_t recomputes xn = (res_next * r) * nw bitwise identically. */
KERNEL ie_hc_norm_rn_t(const G float *a, const G float *c, const G float *inj, float escale, G float *res_next,
                       const G float *nw, G float *xn, G u8 *xq, float eps, u32 as, u32 cs, u32 is, u32 rs, u32 xs,
                       u32 qs) {
  a = TOKC(a, as);
  c = c ? TOKC(c, cs) : c;
  inj = TOKC(inj, is);
  res_next = TOK(res_next, rs);
  xn = TOK(xn, xs);
  xq = TOK(xq, qs);
  const u32 s = wgid(), t0 = tid(), wid = t0 >> 5, l = lane();
  const u32 kn = HC_N / NT, nbt = (HC_NH * HC_N) >> 5;
  const float ws = c ? 2.0f * sigmoidf(inj[s] * escale) : 0.0f;
  float v[HC_N / NT], wv[HC_N / NT];
  float ss = 0.0f;
#pragma unroll
  for (u32 k = 0; k < kn; k++) {
    const u32 j = s * HC_N + t0 + k * NT;
    v[k] = c ? a[j] + c[t0 + k * NT] * ws : a[j];
    wv[k] = nw[j];
    ss += v[k] * v[k];
  }
  ss = wave_sum_all(ss);
  if (l == 0u) q4_red[wid] = ss;
  lbarrier();
  float tot = 0.0f;
#pragma unroll
  for (u32 k = 0; k < 8u; k++) tot += q4_red[k];
  const float r = 1.0f / __builtin_sqrtf(tot / (float)HC_N + eps);
  if (t0 == 0u) xn[s] = r;
#pragma unroll
  for (u32 k = 0; k < kn; k++) {
    const u32 j = s * HC_N + t0 + k * NT;
    const float y = v[k] * r * wv[k];
    if (c) res_next[j] = v[k];
    quant_wave(y, j >> 5, xq, nbt);
  }
}


/* Vectorized 4-streams-in-1-WG HC combine + RMSNorm + Q8_0 quant (grid (1, T), block 256).
 * Loads c ONCE into registers across all 4 streams; 128-bit float4 a/c/nw/res_next + 64-bit packed u64 xq. */
static LDS float hc_f4_red[4u][8u];

static inline __attribute__((always_inline)) void hc_norm_rn_f4_body(
    const G float *a, const G float *c, const G float *inj, float escale, G float *res_next,
    const G float *nw, G float *xn, G u8 *xq, float eps, u32 as, u32 cs, u32 is, u32 rs, u32 xs, u32 qs,
    const int use_nt) {
  a = TOKC(a, as);
  c = c ? TOKC(c, cs) : c;
  inj = TOKC(inj, is);
  res_next = TOK(res_next, rs);
  xn = TOK(xn, xs);
  xq = TOK(xq, qs);

  const u32 t0 = tid(), wid = t0 >> 5, l = lane();
  const u32 g = l >> 2, ii = l & 3u;
  const u32 b = wid * 8u + g;       /* Q8 block 0..63 within stream */
  const u32 e0 = b * 32u + 8u * ii; /* element offset 0..2040 within stream (8-elem aligned) */

  f32x4 c0 = (f32x4)(0.0f), c1 = (f32x4)(0.0f);
  if (c) {
    c0 = *(const G f32x4 *)(c + e0);
    c1 = *(const G f32x4 *)(c + e0 + 4u);
  }

#pragma clang loop unroll(disable)
  for (u32 s = 0u; s < HC_NH; s++) {
    const float ws = c ? 2.0f * sigmoidf(inj[s] * escale) : 0.0f;
    const G f32x4 *ap = (const G f32x4 *)(a + s * HC_N + e0);
    const f32x4 a0 = use_nt ? __builtin_nontemporal_load(ap) : ap[0];
    const f32x4 a1 = use_nt ? __builtin_nontemporal_load(ap + 1u) : ap[1];
    const f32x4 v0 = c ? (a0 + c0 * ws) : a0;
    const f32x4 v1 = c ? (a1 + c1 * ws) : a1;
    if (c) {
      G f32x4 *rp = (G f32x4 *)(res_next + s * HC_N + e0);
      if (use_nt) {
        __builtin_nontemporal_store(v0, rp);
        __builtin_nontemporal_store(v1, rp + 1u);
      } else {
        rp[0] = v0;
        rp[1] = v1;
      }
    }
    float ss = v0.x * v0.x + v0.y * v0.y + v0.z * v0.z + v0.w * v0.w
             + v1.x * v1.x + v1.y * v1.y + v1.z * v1.z + v1.w * v1.w;
    ss = wave_sum_all(ss);
    if (l == 0u) hc_f4_red[s][wid] = ss;
    lbarrier();
    const float tot = ((hc_f4_red[s][0] + hc_f4_red[s][1]) + (hc_f4_red[s][2] + hc_f4_red[s][3]))
                    + ((hc_f4_red[s][4] + hc_f4_red[s][5]) + (hc_f4_red[s][6] + hc_f4_red[s][7]));
    const float r = 1.0f / __builtin_sqrtf(tot * (1.0f / (float)HC_N) + eps);
    if (t0 == 0u) xn[s] = r;

    const G f32x4 *np = (const G f32x4 *)(nw + s * HC_N + e0);
    const f32x4 y0 = (v0 * r) * np[0];
    const f32x4 y1 = (v1 * r) * np[1];

    float am = __builtin_fmaxf(__builtin_fmaxf(__builtin_fabsf(y0.x), __builtin_fabsf(y0.y)),
                               __builtin_fmaxf(__builtin_fabsf(y0.z), __builtin_fabsf(y0.w)));
    am = __builtin_fmaxf(am, __builtin_fmaxf(__builtin_fmaxf(__builtin_fabsf(y1.x), __builtin_fabsf(y1.y)),
                                             __builtin_fmaxf(__builtin_fabsf(y1.z), __builtin_fabsf(y1.w))));
    am = __builtin_fmaxf(am, I2F(__builtin_amdgcn_update_dpp(F2I(am), F2I(am), 0xB1, 0xF, 0xF, false)));
    am = __builtin_fmaxf(am, I2F(__builtin_amdgcn_update_dpp(F2I(am), F2I(am), 0x4E, 0xF, 0xF, false)));
    const float d = am / 127.0f;
    const float inv_d = d != 0.0f ? (1.0f / d) : 0.0f;

    int q0 = (int)__builtin_roundf(y0.x * inv_d); q0 = q0 > 127 ? 127 : (q0 < -127 ? -127 : q0);
    int q1 = (int)__builtin_roundf(y0.y * inv_d); q1 = q1 > 127 ? 127 : (q1 < -127 ? -127 : q1);
    int q2 = (int)__builtin_roundf(y0.z * inv_d); q2 = q2 > 127 ? 127 : (q2 < -127 ? -127 : q2);
    int q3 = (int)__builtin_roundf(y0.w * inv_d); q3 = q3 > 127 ? 127 : (q3 < -127 ? -127 : q3);
    int q4 = (int)__builtin_roundf(y1.x * inv_d); q4 = q4 > 127 ? 127 : (q4 < -127 ? -127 : q4);
    int q5 = (int)__builtin_roundf(y1.y * inv_d); q5 = q5 > 127 ? 127 : (q5 < -127 ? -127 : q5);
    int q6 = (int)__builtin_roundf(y1.z * inv_d); q6 = q6 > 127 ? 127 : (q6 < -127 ? -127 : q6);
    int q7 = (int)__builtin_roundf(y1.w * inv_d); q7 = q7 > 127 ? 127 : (q7 < -127 ? -127 : q7);

    const u32 lo4 = ((u32)(u8)(i8)q0) | (((u32)(u8)(i8)q1) << 8) | (((u32)(u8)(i8)q2) << 16) | (((u32)(u8)(i8)q3) << 24);
    const u32 hi4 = ((u32)(u8)(i8)q4) | (((u32)(u8)(i8)q5) << 8) | (((u32)(u8)(i8)q6) << 16) | (((u32)(u8)(i8)q7) << 24);
    const unsigned long long pack8 = ((unsigned long long)hi4 << 32) | (unsigned long long)lo4;
    const u32 sb = s * 64u + b;
    *(G unsigned long long *)(xq + sb * 32u + 8u * ii) = pack8;

    u32 asum = (u32)(q0 + q1 + q2 + q3 + q4 + q5 + q6 + q7);
    asum += (u32)__builtin_amdgcn_update_dpp((int)asum, (int)asum, 0xB1, 0xF, 0xF, false);
    asum += (u32)__builtin_amdgcn_update_dpp((int)asum, (int)asum, 0x4E, 0xF, 0xF, false);
    if (ii == 0u) ((G float *)(xq + 32u * 256u))[sb] = d;
    if (ii == 1u) ((G u32 *)(xq + 36u * 256u))[sb] = asum;
  }
}


#if defined(__GFX11__)
/* === Patch 12A: Half-precision (BF16 / FP16) 4-stream HC norm (4x128b NT MLP, 1 lbarrier, -10.5 GB DRAM!) === */
typedef f16 h12_h4 __attribute__((ext_vector_type(4)));
typedef u32 h12_u2 __attribute__((ext_vector_type(2)));

static inline __attribute__((always_inline)) f32x4 h12_ld4(const G void *p, const int is_bf16) {
  if (is_bf16) {
    const h12_u2 v = __builtin_nontemporal_load((const G h12_u2 *)p);
    return (f32x4){
        __builtin_bit_cast(float, (v.x & 0xFFFFu) << 16),
        __builtin_bit_cast(float, v.x & 0xFFFF0000u),
        __builtin_bit_cast(float, (v.y & 0xFFFFu) << 16),
        __builtin_bit_cast(float, v.y & 0xFFFF0000u),
    };
  } else {
    const h12_h4 h = __builtin_nontemporal_load((const G h12_h4 *)p);
    return __builtin_convertvector(h, f32x4);
  }
}

static inline __attribute__((always_inline)) u32 h12_rne_bf16(float x) {
  const u32 u = __builtin_bit_cast(u32, x);
  return (u + 0x7FFFu + ((u >> 16) & 1u)) & 0xFFFF0000u;
}

static inline __attribute__((always_inline)) void h12_st4(f32x4 v, G void *p, const int is_bf16) {
  if (is_bf16) {
    const u32 h0 = h12_rne_bf16(v.x), h1 = h12_rne_bf16(v.y);
    const u32 h2 = h12_rne_bf16(v.z), h3 = h12_rne_bf16(v.w);
    const h12_u2 pk = {(h0 >> 16) | h1, (h2 >> 16) | h3};
    __builtin_nontemporal_store(pk, (G h12_u2 *)p);
  } else {
    const f32x4 vc = {
        __builtin_fminf(__builtin_fmaxf(v.x, -65504.0f), 65504.0f),
        __builtin_fminf(__builtin_fmaxf(v.y, -65504.0f), 65504.0f),
        __builtin_fminf(__builtin_fmaxf(v.z, -65504.0f), 65504.0f),
        __builtin_fminf(__builtin_fmaxf(v.w, -65504.0f), 65504.0f),
    };
    const h12_h4 h = __builtin_convertvector(vc, h12_h4);
    __builtin_nontemporal_store(h, (G h12_h4 *)p);
  }
}

/* Hot kernel (77/79 blocks): half A -> half RN with 4x128b NT loads in flight, 4x128b NT stores, ONLY 1 lbarrier! */
static inline __attribute__((always_inline)) void hc_norm_h2h_body(
    const G u16 *a, const G float *c, const G float *inj, float escale, G u16 *res_next,
    const G float *nw, G float *xn, G u8 *xq, float eps, u32 as_h, u32 cs, u32 is, u32 rs_h, u32 xs, u32 qs,
    const int is_bf16) {
  const u32 tok = tokid();
  a = (const G u16 *)((const G u8 *)a + (unsigned long)tok * as_h);
  if (c) c = (const G float *)((const G u8 *)c + (unsigned long)tok * cs);
  inj = (const G float *)((const G u8 *)inj + (unsigned long)tok * is);
  res_next = (G u16 *)((G u8 *)res_next + (unsigned long)tok * rs_h);
  xn = (G float *)((G u8 *)xn + (unsigned long)tok * xs);
  xq += (unsigned long)tok * qs;

  const u32 t0 = tid(), wid = t0 >> 5, l = lane();
  const u32 b = t0 >> 2, ii = t0 & 3u, e0 = b * 32u + 8u * ii;

  f32x4 c0 = (f32x4)(0.0f), c1 = (f32x4)(0.0f);
  if (c) {
    c0 = *(const G f32x4 *)(c + e0);
    c1 = *(const G f32x4 *)(c + e0 + 4u);
  }
  float ws[4];
#pragma unroll
  for (u32 s = 0u; s < HC_NH; s++) ws[s] = c ? 2.0f * sigmoidf(inj[s] * escale) : 0.0f;

  f32x4 v0[4], v1[4];
#pragma unroll
  for (u32 s = 0u; s < HC_NH; s++) {
    const G u16 *ap = a + s * HC_N + e0;
    const f32x4 a0 = h12_ld4(ap, is_bf16);
    const f32x4 a1 = h12_ld4(ap + 4u, is_bf16);
    v0[s] = c ? (a0 + c0 * ws[s]) : a0;
    v1[s] = c ? (a1 + c1 * ws[s]) : a1;
  }

#pragma unroll
  for (u32 s = 0u; s < HC_NH; s++) {
    if (c) {
      G u16 *rp = res_next + s * HC_N + e0;
      h12_st4(v0[s], rp, is_bf16);
      h12_st4(v1[s], rp + 4u, is_bf16);
    }
    float ss = v0[s].x * v0[s].x + v0[s].y * v0[s].y + v0[s].z * v0[s].z + v0[s].w * v0[s].w
             + v1[s].x * v1[s].x + v1[s].y * v1[s].y + v1[s].z * v1[s].z + v1[s].w * v1[s].w;
    ss = wave_sum_all(ss);
    if (l == 0u) hc_f4_red[s][wid] = ss;
  }
  lbarrier();

#pragma unroll
  for (u32 s = 0u; s < HC_NH; s++) {
    const float tot = ((hc_f4_red[s][0] + hc_f4_red[s][1]) + (hc_f4_red[s][2] + hc_f4_red[s][3]))
                    + ((hc_f4_red[s][4] + hc_f4_red[s][5]) + (hc_f4_red[s][6] + hc_f4_red[s][7]));
    const float r = 1.0f / __builtin_sqrtf(tot * (1.0f / (float)HC_N) + eps);
    if (t0 == 0u) xn[s] = r;

    const G f32x4 *np = (const G f32x4 *)(nw + s * HC_N + e0);
    const f32x4 y0 = (v0[s] * r) * np[0];
    const f32x4 y1 = (v1[s] * r) * np[1];

    float am = __builtin_fmaxf(__builtin_fmaxf(__builtin_fabsf(y0.x), __builtin_fabsf(y0.y)),
                               __builtin_fmaxf(__builtin_fabsf(y0.z), __builtin_fabsf(y0.w)));
    am = __builtin_fmaxf(am, __builtin_fmaxf(__builtin_fmaxf(__builtin_fabsf(y1.x), __builtin_fabsf(y1.y)),
                                             __builtin_fmaxf(__builtin_fabsf(y1.z), __builtin_fabsf(y1.w))));
    am = __builtin_fmaxf(am, I2F(__builtin_amdgcn_update_dpp(F2I(am), F2I(am), 0xB1, 0xF, 0xF, false)));
    am = __builtin_fmaxf(am, I2F(__builtin_amdgcn_update_dpp(F2I(am), F2I(am), 0x4E, 0xF, 0xF, false)));
    const float d = am / 127.0f;
    const float inv_d = d != 0.0f ? (1.0f / d) : 0.0f;

    int q0 = (int)__builtin_roundf(y0.x * inv_d); q0 = q0 > 127 ? 127 : (q0 < -127 ? -127 : q0);
    int q1 = (int)__builtin_roundf(y0.y * inv_d); q1 = q1 > 127 ? 127 : (q1 < -127 ? -127 : q1);
    int q2 = (int)__builtin_roundf(y0.z * inv_d); q2 = q2 > 127 ? 127 : (q2 < -127 ? -127 : q2);
    int q3 = (int)__builtin_roundf(y0.w * inv_d); q3 = q3 > 127 ? 127 : (q3 < -127 ? -127 : q3);
    int q4 = (int)__builtin_roundf(y1.x * inv_d); q4 = q4 > 127 ? 127 : (q4 < -127 ? -127 : q4);
    int q5 = (int)__builtin_roundf(y1.y * inv_d); q5 = q5 > 127 ? 127 : (q5 < -127 ? -127 : q5);
    int q6 = (int)__builtin_roundf(y1.z * inv_d); q6 = q6 > 127 ? 127 : (q6 < -127 ? -127 : q6);
    int q7 = (int)__builtin_roundf(y1.w * inv_d); q7 = q7 > 127 ? 127 : (q7 < -127 ? -127 : q7);

    const u32 lo4 = ((u32)(u8)(i8)q0) | (((u32)(u8)(i8)q1) << 8) | (((u32)(u8)(i8)q2) << 16) | (((u32)(u8)(i8)q3) << 24);
    const u32 hi4 = ((u32)(u8)(i8)q4) | (((u32)(u8)(i8)q5) << 8) | (((u32)(u8)(i8)q6) << 16) | (((u32)(u8)(i8)q7) << 24);
    const unsigned long long pack8 = ((unsigned long long)hi4 << 32) | (unsigned long long)lo4;
    const u32 sb = s * 64u + b;
    *(G unsigned long long *)(xq + sb * 32u + 8u * ii) = pack8;

    u32 asum = (u32)(q0 + q1 + q2 + q3 + q4 + q5 + q6 + q7);
    asum += (u32)__builtin_amdgcn_update_dpp((int)asum, (int)asum, 0xB1, 0xF, 0xF, false);
    asum += (u32)__builtin_amdgcn_update_dpp((int)asum, (int)asum, 0x4E, 0xF, 0xF, false);
    if (ii == 0u) ((G float *)(xq + 32u * 256u))[sb] = d;
    if (ii == 1u) ((G u32 *)(xq + 36u * 256u))[sb] = asum;
  }
}

/* Boundary transition kernel: io_mode=0 (f32->half) or io_mode=1 (half->f32) */
static inline __attribute__((always_inline)) void hc_norm_hedge_body(
    const G void *a_raw, const G float *c, const G float *inj, float escale, G void *rn_raw,
    const G float *nw, G float *xn, G u8 *xq, float eps, u32 as, u32 cs, u32 is, u32 rs, u32 xs, u32 qs,
    u32 io_mode, const int is_bf16) {
  const u32 tok = tokid();
  const int in_h = (io_mode & 1u) != 0u, out_h = !in_h;
  const G u8 *ab = (const G u8 *)a_raw + (unsigned long)tok * (in_h ? (as >> 1) : as);
  if (c) c = (const G float *)((const G u8 *)c + (unsigned long)tok * cs);
  inj = (const G float *)((const G u8 *)inj + (unsigned long)tok * is);
  G u8 *rb = (G u8 *)rn_raw + (unsigned long)tok * (out_h ? (rs >> 1) : rs);
  xn = (G float *)((G u8 *)xn + (unsigned long)tok * xs);
  xq += (unsigned long)tok * qs;

  const u32 t0 = tid(), wid = t0 >> 5, l = lane();
  const u32 b = t0 >> 2, ii = t0 & 3u, e0 = b * 32u + 8u * ii;

  f32x4 c0 = (f32x4)(0.0f), c1 = (f32x4)(0.0f);
  if (c) {
    c0 = *(const G f32x4 *)(c + e0);
    c1 = *(const G f32x4 *)(c + e0 + 4u);
  }
#pragma clang loop unroll(disable)
  for (u32 s = 0u; s < HC_NH; s++) {
    const float ws = c ? 2.0f * sigmoidf(inj[s] * escale) : 0.0f;
    f32x4 a0, a1;
    if (in_h) {
      const G u16 *ap = (const G u16 *)ab + s * HC_N + e0;
      a0 = h12_ld4(ap, is_bf16);
      a1 = h12_ld4(ap + 4u, is_bf16);
    } else {
      const G f32x4 *ap = (const G f32x4 *)((const G float *)ab + s * HC_N + e0);
      a0 = __builtin_nontemporal_load(ap);
      a1 = __builtin_nontemporal_load(ap + 1u);
    }
    const f32x4 v0 = c ? (a0 + c0 * ws) : a0;
    const f32x4 v1 = c ? (a1 + c1 * ws) : a1;
    if (c) {
      if (out_h) {
        G u16 *rp = (G u16 *)rb + s * HC_N + e0;
        h12_st4(v0, rp, is_bf16);
        h12_st4(v1, rp + 4u, is_bf16);
      } else {
        G f32x4 *rp = (G f32x4 *)((G float *)rb + s * HC_N + e0);
        __builtin_nontemporal_store(v0, rp);
        __builtin_nontemporal_store(v1, rp + 1u);
      }
    }
    float ss = v0.x * v0.x + v0.y * v0.y + v0.z * v0.z + v0.w * v0.w
             + v1.x * v1.x + v1.y * v1.y + v1.z * v1.z + v1.w * v1.w;
    ss = wave_sum_all(ss);
    if (l == 0u) hc_f4_red[s][wid] = ss;
    lbarrier();
    const float tot = ((hc_f4_red[s][0] + hc_f4_red[s][1]) + (hc_f4_red[s][2] + hc_f4_red[s][3]))
                    + ((hc_f4_red[s][4] + hc_f4_red[s][5]) + (hc_f4_red[s][6] + hc_f4_red[s][7]));
    const float r = 1.0f / __builtin_sqrtf(tot * (1.0f / (float)HC_N) + eps);
    if (t0 == 0u) xn[s] = r;

    const G f32x4 *np = (const G f32x4 *)(nw + s * HC_N + e0);
    const f32x4 y0 = (v0 * r) * np[0];
    const f32x4 y1 = (v1 * r) * np[1];

    float am = __builtin_fmaxf(__builtin_fmaxf(__builtin_fabsf(y0.x), __builtin_fabsf(y0.y)),
                               __builtin_fmaxf(__builtin_fabsf(y0.z), __builtin_fabsf(y0.w)));
    am = __builtin_fmaxf(am, __builtin_fmaxf(__builtin_fmaxf(__builtin_fabsf(y1.x), __builtin_fabsf(y1.y)),
                                             __builtin_fmaxf(__builtin_fabsf(y1.z), __builtin_fabsf(y1.w))));
    am = __builtin_fmaxf(am, I2F(__builtin_amdgcn_update_dpp(F2I(am), F2I(am), 0xB1, 0xF, 0xF, false)));
    am = __builtin_fmaxf(am, I2F(__builtin_amdgcn_update_dpp(F2I(am), F2I(am), 0x4E, 0xF, 0xF, false)));
    const float d = am / 127.0f;
    const float inv_d = d != 0.0f ? (1.0f / d) : 0.0f;

    int q0 = (int)__builtin_roundf(y0.x * inv_d); q0 = q0 > 127 ? 127 : (q0 < -127 ? -127 : q0);
    int q1 = (int)__builtin_roundf(y0.y * inv_d); q1 = q1 > 127 ? 127 : (q1 < -127 ? -127 : q1);
    int q2 = (int)__builtin_roundf(y0.z * inv_d); q2 = q2 > 127 ? 127 : (q2 < -127 ? -127 : q2);
    int q3 = (int)__builtin_roundf(y0.w * inv_d); q3 = q3 > 127 ? 127 : (q3 < -127 ? -127 : q3);
    int q4 = (int)__builtin_roundf(y1.x * inv_d); q4 = q4 > 127 ? 127 : (q4 < -127 ? -127 : q4);
    int q5 = (int)__builtin_roundf(y1.y * inv_d); q5 = q5 > 127 ? 127 : (q5 < -127 ? -127 : q5);
    int q6 = (int)__builtin_roundf(y1.z * inv_d); q6 = q6 > 127 ? 127 : (q6 < -127 ? -127 : q6);
    int q7 = (int)__builtin_roundf(y1.w * inv_d); q7 = q7 > 127 ? 127 : (q7 < -127 ? -127 : q7);

    const u32 lo4 = ((u32)(u8)(i8)q0) | (((u32)(u8)(i8)q1) << 8) | (((u32)(u8)(i8)q2) << 16) | (((u32)(u8)(i8)q3) << 24);
    const u32 hi4 = ((u32)(u8)(i8)q4) | (((u32)(u8)(i8)q5) << 8) | (((u32)(u8)(i8)q6) << 16) | (((u32)(u8)(i8)q7) << 24);
    const unsigned long long pack8 = ((unsigned long long)hi4 << 32) | (unsigned long long)lo4;
    const u32 sb = s * 64u + b;
    *(G unsigned long long *)(xq + sb * 32u + 8u * ii) = pack8;

    u32 asum = (u32)(q0 + q1 + q2 + q3 + q4 + q5 + q6 + q7);
    asum += (u32)__builtin_amdgcn_update_dpp((int)asum, (int)asum, 0xB1, 0xF, 0xF, false);
    asum += (u32)__builtin_amdgcn_update_dpp((int)asum, (int)asum, 0x4E, 0xF, 0xF, false);
    if (ii == 0u) ((G float *)(xq + 32u * 256u))[sb] = d;
    if (ii == 1u) ((G u32 *)(xq + 36u * 256u))[sb] = asum;
  }
}

KERNEL ie_hc_norm_rn_h2h_f16(const G u16 *a, const G float *c, const G float *inj, float escale, G u16 *res_next,
                             const G float *nw, G float *xn, G u8 *xq, float eps, u32 as_h, u32 cs, u32 is, u32 rs_h,
                             u32 xs, u32 qs) {
  hc_norm_h2h_body(a, c, inj, escale, res_next, nw, xn, xq, eps, as_h, cs, is, rs_h, xs, qs, 0);
}
KERNEL ie_hc_norm_rn_h2h_bf16(const G u16 *a, const G float *c, const G float *inj, float escale, G u16 *res_next,
                              const G float *nw, G float *xn, G u8 *xq, float eps, u32 as_h, u32 cs, u32 is, u32 rs_h,
                              u32 xs, u32 qs) {
  hc_norm_h2h_body(a, c, inj, escale, res_next, nw, xn, xq, eps, as_h, cs, is, rs_h, xs, qs, 1);
}
KERNEL ie_hc_norm_rn_hedge_f16(const G void *a, const G float *c, const G float *inj, float escale, G void *res_next,
                               const G float *nw, G float *xn, G u8 *xq, float eps, u32 as, u32 cs, u32 is, u32 rs,
                               u32 xs, u32 qs, u32 io_mode) {
  hc_norm_hedge_body(a, c, inj, escale, res_next, nw, xn, xq, eps, as, cs, is, rs, xs, qs, io_mode, 0);
}
KERNEL ie_hc_norm_rn_hedge_bf16(const G void *a, const G float *c, const G float *inj, float escale, G void *res_next,
                                const G float *nw, G float *xn, G u8 *xq, float eps, u32 as, u32 cs, u32 is, u32 rs,
                                u32 xs, u32 qs, u32 io_mode) {
  hc_norm_hedge_body(a, c, inj, escale, res_next, nw, xn, xq, eps, as, cs, is, rs, xs, qs, io_mode, 1);
}
#endif

KERNEL ie_hc_norm_rn_f4(const G float *a, const G float *c, const G float *inj, float escale, G float *res_next,
                        const G float *nw, G float *xn, G u8 *xq, float eps, u32 as, u32 cs, u32 is, u32 rs, u32 xs,
                        u32 qs) {
  hc_norm_rn_f4_body(a, c, inj, escale, res_next, nw, xn, xq, eps, as, cs, is, rs, xs, qs, 0);
}

KERNEL ie_hc_norm_rn_f4_nt(const G float *a, const G float *c, const G float *inj, float escale, G float *res_next,
                           const G float *nw, G float *xn, G u8 *xq, float eps, u32 as, u32 cs, u32 is, u32 rs, u32 xs,
                           u32 qs) {
  hc_norm_rn_f4_body(a, c, inj, escale, res_next, nw, xn, xq, eps, as, cs, is, rs, xs, qs, 1);
}

/* Grid n / 32, block 256, T = 1; lo has 256 values (the w_up GEMV: nb = 8, one block per lane, 8 lanes per row) and
 * there are 4 streams (the 4 lane groups of a wave: stream s = lane / 8). Wave v of workgroup g does dims
 * d = 32 g + 4 v + k (k < 4): it first issues the loads of their 16 weight rows and of xn, then every workgroup
 * quantizes silu(lo * sescale) into LDS (ie_hc_silu); the row sums follow the order of ie_gemv_q8q8's wave tree
 * (lane 0 of each group adds ((a0 + a4) + (a2 + a6)) + ((a1 + a5) + (a3 + a7)), as lane 0 of the full tree does
 * when only lanes 0-7 hold blocks); then the mix (ie_hc_mix), and wave 0 writes the 32 results and their Q8 block. */

/* decode-mk: 4-WG/token temporal f32x4 HC combine + RMSNorm + Q8_0 quant for small T=2..16 (IE_HC_NORM_T8=1).
 * Grid (HC_NH, T) = (4, 8) = 32 WGs across 20 WGPs (4x parallelism vs 8 WGs, 1 lbarrier vs 4),
 * temporal loads/stores keep 256 KB res_next 100% hot in L2/MALL! 0-ULP BITWISE EXACT vs ie_hc_norm_rn_f4! */
KERNEL ie_hc_norm_rn_f4_s(const G float *a, const G float *c, const G float *inj, float escale, G float *res_next,
                          const G float *nw, G float *xn, G u8 *xq, float eps, u32 as, u32 cs, u32 is, u32 rs, u32 xs,
                          u32 qs) {
  a = TOKC(a, as);
  c = c ? TOKC(c, cs) : c;
  inj = TOKC(inj, is);
  res_next = TOK(res_next, rs);
  xn = TOK(xn, xs);
  xq = TOK(xq, qs);

  const u32 s = wgid(), t0 = tid(), wid = t0 >> 5, l = lane();
  const u32 g = l >> 2, ii = l & 3u;
  const u32 b = wid * 8u + g;       /* Q8 block 0..63 within stream */
  const u32 e0 = b * 32u + 8u * ii; /* element offset 0..2040 within stream (8-elem aligned) */

  const float ws = c ? 2.0f * sigmoidf(inj[s] * escale) : 0.0f;
  const G f32x4 *ap = (const G f32x4 *)(a + s * HC_N + e0);
  const f32x4 a0 = ap[0], a1 = ap[1];
  f32x4 v0 = a0, v1 = a1;
  if (c) {
    const G f32x4 *cp = (const G f32x4 *)(c + e0);
    v0 = a0 + cp[0] * ws;
    v1 = a1 + cp[1] * ws;
    G f32x4 *rp = (G f32x4 *)(res_next + s * HC_N + e0);
    rp[0] = v0;
    rp[1] = v1;
  }
  float ss = v0.x * v0.x + v0.y * v0.y + v0.z * v0.z + v0.w * v0.w
           + v1.x * v1.x + v1.y * v1.y + v1.z * v1.z + v1.w * v1.w;
  ss = wave_sum_all(ss);
  if (l == 0u) q4_red[wid] = ss;
  lbarrier();
  const float tot = ((q4_red[0] + q4_red[1]) + (q4_red[2] + q4_red[3]))
                  + ((q4_red[4] + q4_red[5]) + (q4_red[6] + q4_red[7]));
  const float r = 1.0f / __builtin_sqrtf(tot * (1.0f / (float)HC_N) + eps);
  if (t0 == 0u) xn[s] = r;

  const G f32x4 *np = (const G f32x4 *)(nw + s * HC_N + e0);
  const f32x4 y0 = (v0 * r) * np[0];
  const f32x4 y1 = (v1 * r) * np[1];

  float am = __builtin_fmaxf(__builtin_fmaxf(__builtin_fabsf(y0.x), __builtin_fabsf(y0.y)),
                             __builtin_fmaxf(__builtin_fabsf(y0.z), __builtin_fabsf(y0.w)));
  am = __builtin_fmaxf(am, __builtin_fmaxf(__builtin_fmaxf(__builtin_fabsf(y1.x), __builtin_fabsf(y1.y)),
                                           __builtin_fmaxf(__builtin_fabsf(y1.z), __builtin_fabsf(y1.w))));
  am = __builtin_fmaxf(am, I2F(__builtin_amdgcn_update_dpp(F2I(am), F2I(am), 0xB1, 0xF, 0xF, false)));
  am = __builtin_fmaxf(am, I2F(__builtin_amdgcn_update_dpp(F2I(am), F2I(am), 0x4E, 0xF, 0xF, false)));
  const float d = am / 127.0f;
  const float inv_d = d != 0.0f ? (1.0f / d) : 0.0f;

  int q0 = (int)__builtin_roundf(y0.x * inv_d); q0 = q0 > 127 ? 127 : (q0 < -127 ? -127 : q0);
  int q1 = (int)__builtin_roundf(y0.y * inv_d); q1 = q1 > 127 ? 127 : (q1 < -127 ? -127 : q1);
  int q2 = (int)__builtin_roundf(y0.z * inv_d); q2 = q2 > 127 ? 127 : (q2 < -127 ? -127 : q2);
  int q3 = (int)__builtin_roundf(y0.w * inv_d); q3 = q3 > 127 ? 127 : (q3 < -127 ? -127 : q3);
  int q4 = (int)__builtin_roundf(y1.x * inv_d); q4 = q4 > 127 ? 127 : (q4 < -127 ? -127 : q4);
  int q5 = (int)__builtin_roundf(y1.y * inv_d); q5 = q5 > 127 ? 127 : (q5 < -127 ? -127 : q5);
  int q6 = (int)__builtin_roundf(y1.z * inv_d); q6 = q6 > 127 ? 127 : (q6 < -127 ? -127 : q6);
  int q7 = (int)__builtin_roundf(y1.w * inv_d); q7 = q7 > 127 ? 127 : (q7 < -127 ? -127 : q7);

  const u32 lo4 = ((u32)(u8)(i8)q0) | (((u32)(u8)(i8)q1) << 8) | (((u32)(u8)(i8)q2) << 16) | (((u32)(u8)(i8)q3) << 24);
  const u32 hi4 = ((u32)(u8)(i8)q4) | (((u32)(u8)(i8)q5) << 8) | (((u32)(u8)(i8)q6) << 16) | (((u32)(u8)(i8)q7) << 24);
  const unsigned long long pack8 = ((unsigned long long)hi4 << 32) | (unsigned long long)lo4;
  const u32 sb = s * 64u + b;
  *(G unsigned long long *)(xq + sb * 32u + 8u * ii) = pack8;

  u32 asum = (u32)(q0 + q1 + q2 + q3 + q4 + q5 + q6 + q7);
  asum += (u32)__builtin_amdgcn_update_dpp((int)asum, (int)asum, 0xB1, 0xF, 0xF, false);
  asum += (u32)__builtin_amdgcn_update_dpp((int)asum, (int)asum, 0x4E, 0xF, 0xF, false);
  if (ii == 0u) ((G float *)(xq + 32u * 256u))[sb] = d;
  if (ii == 1u) ((G u32 *)(xq + 36u * 256u))[sb] = asum;
}


/* decode-mk: Fused T=2..8 ie_hc_norm_rn_f4_s + Split-K=4 ie_gemv_q8q8_xt8_sk4 (IE_HCND_XT8=1, -80 launches/step!).
 * Grid 68 WGs (17 row-groups x 4 K-splits = 1 concurrent pass on 40 CUs, 18.4 KB LDS, w=16):
 *   - WGs 0..4*T-1: run f32x4 temporal hc_norm_rn_f4_s, signal cnt[0], then overlap 8x GX_WLD with xq staging.
 *   - WGs 4*T..67: preload 8x GX_WLD (1.15 MB!) BEFORE spinning on cnt[0] < 4*T -> overlaps DRAM behind hc_norm!
 * 0-ULP BITWISE EXACT vs ie_hc_norm_rn_f4_s + ie_gemv_q8q8_xt8_sk4! */

/* decode-mk: Fused T=9..16 ie_hc_norm_rn_f4_s + Split-K=4 hc_down (IE_HCND_XT16=1, -78 launches/step!).
 * Grid 68 WGs, 18,448 B LDS (120 concurrent WGs >= 68 = 100% deadlock-free cooperative spin-wait!), w=16:
 *   - WGs 0..4*T-1 (36..64 <= 68): run f32x4 temporal hc_norm_rn_f4_s, signal cnt[0], load 8x GX_WLD.
 *   - WGs 4*T..67: preload 8x GX_WLD BEFORE spinning on cnt[0] < 4*T!
 *   - 2 token passes (t=0..7, then t=8..T-1) reuse 18.4 KB LDS AND the SAME 8x GX_WLD weights in VGPRs!
 * 0-ULP BITWISE EXACT vs ie_hc_norm_rn_f4_s + ie_gemv_q8q8_xt16_sk4! */
KERNEL ie_hc_norm_down_xt16(const G float *a, const G float *c, const G float *inj, float escale, G float *res_next,
                            const G float *nw, G float *xn, G u8 *xq, float eps,
                            u32 as, u32 cs, u32 is, u32 rns, u32 xns, u32 qs_str,
                            const G u32 *qw, const G f16 *qs, G float *y, u32 rows, u32 nb, u32 ys, u32 T,
                            G float *part, G u32 *cnt) {
  const u32 wg = wgid(), t0 = tid(), wv = t0 >> 5, l = lane();
  const u32 rg = wg >> 2, kidx = wg & 3u, ks = 4u;
  const u32 b_base = kidx * 64u;
  const u32 r0 = (u32)__builtin_amdgcn_readfirstlane((int)(rg * 16u + wv * 2u));
  const u32 r1 = r0 + 1u;
  const int has0 = r0 < rows, has1 = r1 < rows;
  const u32 rr0 = has0 ? r0 : 0u, rr1 = has1 ? r1 : rr0;
  const u32 nb_0 = b_base + l, nb_1 = b_base + 32u + l;
  const unsigned long nb8 = (unsigned long)nb * 8ul;
  const G u32 *rwa = qw + (unsigned long)rr0 * nb8, *rwb = qw + (unsigned long)rr1 * nb8;
  const G f16 *rsa = qs + (unsigned long)rr0 * nb, *rsb = qs + (unsigned long)rr1 * nb;

  u32x4 w00a, w01a, w10a, w11a, w00b, w01b, w10b, w11b;
  f16 s0ha, s1ha, s0hb, s1hb;

  const u32 n_norm = 4u * T;
  if (wg < n_norm) {
    const u32 tok = wg >> 2, s = wg & 3u;
    const G float *at = (const G float *)((const G u8 *)a + (unsigned long)tok * as);
    const G float *ct = c ? (const G float *)((const G u8 *)c + (unsigned long)tok * cs) : 0;
    const G float *it = (const G float *)((const G u8 *)inj + (unsigned long)tok * is);
    G float *rnt = (G float *)((G u8 *)res_next + (unsigned long)tok * rns);
    G float *xnt = (G float *)((G u8 *)xn + (unsigned long)tok * xns);
    G u8 *xqt = xq + (unsigned long)tok * qs_str;

    const u32 g4 = l >> 2, ii = l & 3u;
    const u32 b = wv * 8u + g4;
    const u32 e0 = b * 32u + 8u * ii;
    const float ws = ct ? 2.0f * sigmoidf(it[s] * escale) : 0.0f;
    const G f32x4 *ap = (const G f32x4 *)(at + s * HC_N + e0);
    const f32x4 a0 = ap[0], a1 = ap[1];
    f32x4 v0 = a0, v1 = a1;
    if (ct) {
      const G f32x4 *cp = (const G f32x4 *)(ct + e0);
      v0 = a0 + cp[0] * ws;
      v1 = a1 + cp[1] * ws;
      G f32x4 *rp = (G f32x4 *)(rnt + s * HC_N + e0);
      rp[0] = v0;
      rp[1] = v1;
    }
    float ss = v0.x * v0.x + v0.y * v0.y + v0.z * v0.z + v0.w * v0.w
             + v1.x * v1.x + v1.y * v1.y + v1.z * v1.z + v1.w * v1.w;
    ss = wave_sum_all(ss);
    if (l == 0u) xt8_da[0][wv] = ss;
    lbarrier();
    const float tot = ((xt8_da[0][0] + xt8_da[0][1]) + (xt8_da[0][2] + xt8_da[0][3]))
                    + ((xt8_da[0][4] + xt8_da[0][5]) + (xt8_da[0][6] + xt8_da[0][7]));
    const float r = 1.0f / __builtin_sqrtf(tot * (1.0f / (float)HC_N) + eps);
    if (t0 == 0u) xnt[s] = r;

    const G f32x4 *np = (const G f32x4 *)(nw + s * HC_N + e0);
    const f32x4 y0 = (v0 * r) * np[0];
    const f32x4 y1 = (v1 * r) * np[1];

    float am = __builtin_fmaxf(__builtin_fmaxf(__builtin_fabsf(y0.x), __builtin_fabsf(y0.y)),
                               __builtin_fmaxf(__builtin_fabsf(y0.z), __builtin_fabsf(y0.w)));
    am = __builtin_fmaxf(am, __builtin_fmaxf(__builtin_fmaxf(__builtin_fabsf(y1.x), __builtin_fabsf(y1.y)),
                                             __builtin_fmaxf(__builtin_fabsf(y1.z), __builtin_fabsf(y1.w))));
    am = __builtin_fmaxf(am, I2F(__builtin_amdgcn_update_dpp(F2I(am), F2I(am), 0xB1, 0xF, 0xF, false)));
    am = __builtin_fmaxf(am, I2F(__builtin_amdgcn_update_dpp(F2I(am), F2I(am), 0x4E, 0xF, 0xF, false)));
    const float d = am / 127.0f;
    const float inv_d = d != 0.0f ? (1.0f / d) : 0.0f;

    int q0 = (int)__builtin_roundf(y0.x * inv_d); q0 = q0 > 127 ? 127 : (q0 < -127 ? -127 : q0);
    int q1 = (int)__builtin_roundf(y0.y * inv_d); q1 = q1 > 127 ? 127 : (q1 < -127 ? -127 : q1);
    int q2 = (int)__builtin_roundf(y0.z * inv_d); q2 = q2 > 127 ? 127 : (q2 < -127 ? -127 : q2);
    int q3 = (int)__builtin_roundf(y0.w * inv_d); q3 = q3 > 127 ? 127 : (q3 < -127 ? -127 : q3);
    int q4 = (int)__builtin_roundf(y1.x * inv_d); q4 = q4 > 127 ? 127 : (q4 < -127 ? -127 : q4);
    int q5 = (int)__builtin_roundf(y1.y * inv_d); q5 = q5 > 127 ? 127 : (q5 < -127 ? -127 : q5);
    int q6 = (int)__builtin_roundf(y1.z * inv_d); q6 = q6 > 127 ? 127 : (q6 < -127 ? -127 : q6);
    int q7 = (int)__builtin_roundf(y1.w * inv_d); q7 = q7 > 127 ? 127 : (q7 < -127 ? -127 : q7);

    const u32 lo4 = ((u32)(u8)(i8)q0) | (((u32)(u8)(i8)q1) << 8) | (((u32)(u8)(i8)q2) << 16) | (((u32)(u8)(i8)q3) << 24);
    const u32 hi4 = ((u32)(u8)(i8)q4) | (((u32)(u8)(i8)q5) << 8) | (((u32)(u8)(i8)q6) << 16) | (((u32)(u8)(i8)q7) << 24);
    const unsigned long long pack8 = ((unsigned long long)hi4 << 32) | (unsigned long long)lo4;
    const u32 sb = s * 64u + b;
    *(G unsigned long long *)(xqt + sb * 32u + 8u * ii) = pack8;

    u32 asum = (u32)(q0 + q1 + q2 + q3 + q4 + q5 + q6 + q7);
    asum += (u32)__builtin_amdgcn_update_dpp((int)asum, (int)asum, 0xB1, 0xF, 0xF, false);
    asum += (u32)__builtin_amdgcn_update_dpp((int)asum, (int)asum, 0x4E, 0xF, 0xF, false);
    if (ii == 0u) ((G float *)(xqt + 32u * 256u))[sb] = d;
    if (ii == 1u) ((G u32 *)(xqt + 36u * 256u))[sb] = asum;

    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
    barrier();
    if (t0 == 0u) __scoped_atomic_fetch_add(&cnt[0], 1u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
  } else if (has0) {
    w00a = GX_WLD(rwa + nb_0 * 8u); w01a = GX_WLD(rwa + nb_0 * 8u + 4u);
    w10a = GX_WLD(rwa + nb_1 * 8u); w11a = GX_WLD(rwa + nb_1 * 8u + 4u);
    w00b = GX_WLD(rwb + nb_0 * 8u); w01b = GX_WLD(rwb + nb_0 * 8u + 4u);
    w10b = GX_WLD(rwb + nb_1 * 8u); w11b = GX_WLD(rwb + nb_1 * 8u + 4u);
    s0ha = rsa[nb_0]; s1ha = rsa[nb_1]; s0hb = rsb[nb_0]; s1hb = rsb[nb_1];
  }

  if (t0 == 0u) {
    while (__scoped_atomic_load_n(&cnt[0], __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE) < n_norm)
      __builtin_amdgcn_s_sleep(1);
    if (__scoped_atomic_fetch_add(&cnt[1], 1u, __ATOMIC_ACQ_REL, __MEMORY_SCOPE_DEVICE) == 67u) {
      __scoped_atomic_store_n(&cnt[0], 0u, __ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
      __scoped_atomic_store_n(&cnt[1], 0u, __ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
    }
  }
  barrier();
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");

  if (wg < n_norm && has0) {
    w00a = GX_WLD(rwa + nb_0 * 8u); w01a = GX_WLD(rwa + nb_0 * 8u + 4u);
    w10a = GX_WLD(rwa + nb_1 * 8u); w11a = GX_WLD(rwa + nb_1 * 8u + 4u);
    w00b = GX_WLD(rwb + nb_0 * 8u); w01b = GX_WLD(rwb + nb_0 * 8u + 4u);
    w10b = GX_WLD(rwb + nb_1 * 8u); w11b = GX_WLD(rwb + nb_1 * 8u + 4u);
    s0ha = rsa[nb_0]; s1ha = rsa[nb_1]; s0hb = rsb[nb_0]; s1hb = rsb[nb_1];
  }
  __builtin_amdgcn_sched_barrier(0);

  /* Pass 0 (tokens 0..min(8,T)-1) + Pass 1 (tokens 8..T-1) reusing 18.4 KB LDS AND the SAME 8x GX_WLD weights! */
  const unsigned long pbase = ((unsigned long)rg * ks + kidx) * 256ul + (unsigned long)(wv * 2u);
  const u32 nt0 = T < 8u ? T : 8u;
  if (wv < nt0) {
    const G u8 *xt = xq + (unsigned long)wv * qs_str;
    const G u32 *aw = (const G u32 *)xt;
    const G float *da = (const G float *)(xt + 32u * nb);
    const u32 i0 = b_base + l, i1 = b_base + 32u + l;
    xt8_a0[wv][l] = *(const G u32x4 *)(aw + i0 * 8u);
    xt8_a1[wv][l] = *(const G u32x4 *)(aw + i0 * 8u + 4u);
    xt8_da[wv][l] = da[i0];
    xt8_a0[wv][l + 32u] = *(const G u32x4 *)(aw + i1 * 8u);
    xt8_a1[wv][l + 32u] = *(const G u32x4 *)(aw + i1 * 8u + 4u);
    xt8_da[wv][l + 32u] = da[i1];
  }
  lbarrier();
  float m0a = 0.0f, m1a = 0.0f, m0b = 0.0f, m1b = 0.0f;
  if (has0) {
#pragma clang fp contract(off)
    m0a = (float)s0ha; m1a = (float)s1ha; m0b = (float)s0hb; m1b = (float)s1hb;
#pragma clang loop unroll(disable)
    for (u32 t = 0u; t < nt0; t++) {
      const u32x4 a0 = xt8_a0[t][l], a1 = xt8_a1[t][l];
      const u32x4 b0v = xt8_a0[t][l + 32u], b1v = xt8_a1[t][l + 32u];
      const float d_0 = xt8_da[t][l], d_1 = xt8_da[t][l + 32u];
      u32 d0a = ie_dot4_ss(0u, w00a.x, a0.x), d0b = ie_dot4_ss(0u, w00b.x, a0.x);
      d0a = ie_dot4_ss(d0a, w00a.y, a0.y); d0b = ie_dot4_ss(d0b, w00b.y, a0.y);
      d0a = ie_dot4_ss(d0a, w00a.z, a0.z); d0b = ie_dot4_ss(d0b, w00b.z, a0.z);
      d0a = ie_dot4_ss(d0a, w00a.w, a0.w); d0b = ie_dot4_ss(d0b, w00b.w, a0.w);
      d0a = ie_dot4_ss(d0a, w01a.x, a1.x); d0b = ie_dot4_ss(d0b, w01b.x, a1.x);
      d0a = ie_dot4_ss(d0a, w01a.y, a1.y); d0b = ie_dot4_ss(d0b, w01b.y, a1.y);
      d0a = ie_dot4_ss(d0a, w01a.z, a1.z); d0b = ie_dot4_ss(d0b, w01b.z, a1.z);
      d0a = ie_dot4_ss(d0a, w01a.w, a1.w); d0b = ie_dot4_ss(d0b, w01b.w, a1.w);
      float va = 0.0f + (m0a * d_0) * (float)(int)d0a;
      float vb = 0.0f + (m0b * d_0) * (float)(int)d0b;
      u32 d1a = ie_dot4_ss(0u, w10a.x, b0v.x), d1b = ie_dot4_ss(0u, w10b.x, b0v.x);
      d1a = ie_dot4_ss(d1a, w10a.y, b0v.y); d1b = ie_dot4_ss(d1b, w10b.y, b0v.y);
      d1a = ie_dot4_ss(d1a, w10a.z, b0v.z); d1b = ie_dot4_ss(d1b, w10b.z, b0v.z);
      d1a = ie_dot4_ss(d1a, w10a.w, b0v.w); d1b = ie_dot4_ss(d1b, w10b.w, b0v.w);
      d1a = ie_dot4_ss(d1a, w11a.x, b1v.x); d1b = ie_dot4_ss(d1b, w11b.x, b1v.x);
      d1a = ie_dot4_ss(d1a, w11a.y, b1v.y); d1b = ie_dot4_ss(d1b, w11b.y, b1v.y);
      d1a = ie_dot4_ss(d1a, w11a.z, b1v.z); d1b = ie_dot4_ss(d1b, w11b.z, b1v.z);
      d1a = ie_dot4_ss(d1a, w11a.w, b1v.w); d1b = ie_dot4_ss(d1b, w11b.w, b1v.w);
      const float vt0 = wave_tree_f(va + (m1a * d_1) * (float)(int)d1a);
      const float vt1 = wave_tree_f(vb + (m1b * d_1) * (float)(int)d1b);
      if (l == 0u) {
        part[pbase + (unsigned long)t * 16ul] = vt0;
        if (has1) part[pbase + (unsigned long)t * 16ul + 1ul] = vt1;
      }
    }
  }
  if (T > 8u) {
    const u32 nt1 = T - 8u;
    lbarrier();
    if (wv < nt1) {
      const G u8 *xt = xq + (unsigned long)(8u + wv) * qs_str;
      const G u32 *aw = (const G u32 *)xt;
      const G float *da = (const G float *)(xt + 32u * nb);
      const u32 i0 = b_base + l, i1 = b_base + 32u + l;
      xt8_a0[wv][l] = *(const G u32x4 *)(aw + i0 * 8u);
      xt8_a1[wv][l] = *(const G u32x4 *)(aw + i0 * 8u + 4u);
      xt8_da[wv][l] = da[i0];
      xt8_a0[wv][l + 32u] = *(const G u32x4 *)(aw + i1 * 8u);
      xt8_a1[wv][l + 32u] = *(const G u32x4 *)(aw + i1 * 8u + 4u);
      xt8_da[wv][l + 32u] = da[i1];
    }
    lbarrier();
    if (has0) {
#pragma clang fp contract(off)
#pragma clang loop unroll(disable)
      for (u32 t = 0u; t < nt1; t++) {
        const u32x4 a0 = xt8_a0[t][l], a1 = xt8_a1[t][l];
        const u32x4 b0v = xt8_a0[t][l + 32u], b1v = xt8_a1[t][l + 32u];
        const float d_0 = xt8_da[t][l], d_1 = xt8_da[t][l + 32u];
        u32 d0a = ie_dot4_ss(0u, w00a.x, a0.x), d0b = ie_dot4_ss(0u, w00b.x, a0.x);
        d0a = ie_dot4_ss(d0a, w00a.y, a0.y); d0b = ie_dot4_ss(d0b, w00b.y, a0.y);
        d0a = ie_dot4_ss(d0a, w00a.z, a0.z); d0b = ie_dot4_ss(d0b, w00b.z, a0.z);
        d0a = ie_dot4_ss(d0a, w00a.w, a0.w); d0b = ie_dot4_ss(d0b, w00b.w, a0.w);
        d0a = ie_dot4_ss(d0a, w01a.x, a1.x); d0b = ie_dot4_ss(d0b, w01b.x, a1.x);
        d0a = ie_dot4_ss(d0a, w01a.y, a1.y); d0b = ie_dot4_ss(d0b, w01b.y, a1.y);
        d0a = ie_dot4_ss(d0a, w01a.z, a1.z); d0b = ie_dot4_ss(d0b, w01b.z, a1.z);
        d0a = ie_dot4_ss(d0a, w01a.w, a1.w); d0b = ie_dot4_ss(d0b, w01b.w, a1.w);
        float va = 0.0f + (m0a * d_0) * (float)(int)d0a;
        float vb = 0.0f + (m0b * d_0) * (float)(int)d0b;
        u32 d1a = ie_dot4_ss(0u, w10a.x, b0v.x), d1b = ie_dot4_ss(0u, w10b.x, b0v.x);
        d1a = ie_dot4_ss(d1a, w10a.y, b0v.y); d1b = ie_dot4_ss(d1b, w10b.y, b0v.y);
        d1a = ie_dot4_ss(d1a, w10a.z, b0v.z); d1b = ie_dot4_ss(d1b, w10b.z, b0v.z);
        d1a = ie_dot4_ss(d1a, w10a.w, b0v.w); d1b = ie_dot4_ss(d1b, w10b.w, b0v.w);
        d1a = ie_dot4_ss(d1a, w11a.x, b1v.x); d1b = ie_dot4_ss(d1b, w11b.x, b1v.x);
        d1a = ie_dot4_ss(d1a, w11a.y, b1v.y); d1b = ie_dot4_ss(d1b, w11b.y, b1v.y);
        d1a = ie_dot4_ss(d1a, w11a.z, b1v.z); d1b = ie_dot4_ss(d1b, w11b.z, b1v.z);
        d1a = ie_dot4_ss(d1a, w11a.w, b1v.w); d1b = ie_dot4_ss(d1b, w11b.w, b1v.w);
        const float vt0 = wave_tree_f(va + (m1a * d_1) * (float)(int)d1a);
        const float vt1 = wave_tree_f(vb + (m1b * d_1) * (float)(int)d1b);
        if (l == 0u) {
          part[pbase + (unsigned long)(8u + t) * 16ul] = vt0;
          if (has1) part[pbase + (unsigned long)(8u + t) * 16ul + 1ul] = vt1;
        }
      }
    }
  }
  if (!moe_arrive(&cnt[2u + rg], ks)) return;
  {
    const u32 t = t0 >> 4, rm = t0 & 15u, r = rg * 16u + rm;
    if (t < T && r < rows) {
      const unsigned long rbase = (unsigned long)rg * ks * 256ul + (unsigned long)t * 16ul + rm;
      float sum = 0.0f;
      for (u32 s = 0u; s < ks; s++) sum += part[rbase + (unsigned long)s * 256ul];
      y[(unsigned long)t * ys + r] = sum;
    }
  }
}

KERNEL ie_hc_norm_down_xt8(const G float *a, const G float *c, const G float *inj, float escale, G float *res_next,
                           const G float *nw, G float *xn, G u8 *xq, float eps,
                           u32 as, u32 cs, u32 is, u32 rns, u32 xns, u32 qs_str,
                           const G u32 *qw, const G f16 *qs, G float *y, u32 rows, u32 nb, u32 ys, u32 T,
                           G float *part, G u32 *cnt) {
  const u32 wg = wgid(), t0 = tid(), wv = t0 >> 5, l = lane();
  const u32 rg = wg >> 2, kidx = wg & 3u, ks = 4u;
  const u32 b_base = kidx * 64u;
  const u32 r0 = (u32)__builtin_amdgcn_readfirstlane((int)(rg * 16u + wv * 2u));
  const u32 r1 = r0 + 1u;
  const int has0 = r0 < rows, has1 = r1 < rows;
  const u32 rr0 = has0 ? r0 : 0u, rr1 = has1 ? r1 : rr0;
  const u32 nb_0 = b_base + l, nb_1 = b_base + 32u + l;
  const unsigned long nb8 = (unsigned long)nb * 8ul;
  const G u32 *rwa = qw + (unsigned long)rr0 * nb8, *rwb = qw + (unsigned long)rr1 * nb8;
  const G f16 *rsa = qs + (unsigned long)rr0 * nb, *rsb = qs + (unsigned long)rr1 * nb;

  u32x4 w00a, w01a, w10a, w11a, w00b, w01b, w10b, w11b;
  f16 s0ha, s1ha, s0hb, s1hb;

  const u32 n_norm = 4u * T;
  if (wg < n_norm) {
    /* Stage 1: f32x4 temporal hc_norm_rn_f4_s for stream s = wg & 3, token tok = wg >> 2 */
    const u32 tok = wg >> 2, s = wg & 3u;
    const G float *at = (const G float *)((const G u8 *)a + (unsigned long)tok * as);
    const G float *ct = c ? (const G float *)((const G u8 *)c + (unsigned long)tok * cs) : 0;
    const G float *it = (const G float *)((const G u8 *)inj + (unsigned long)tok * is);
    G float *rnt = (G float *)((G u8 *)res_next + (unsigned long)tok * rns);
    G float *xnt = (G float *)((G u8 *)xn + (unsigned long)tok * xns);
    G u8 *xqt = xq + (unsigned long)tok * qs_str;

    const u32 g4 = l >> 2, ii = l & 3u;
    const u32 b = wv * 8u + g4;
    const u32 e0 = b * 32u + 8u * ii;
    const float ws = ct ? 2.0f * sigmoidf(it[s] * escale) : 0.0f;
    const G f32x4 *ap = (const G f32x4 *)(at + s * HC_N + e0);
    const f32x4 a0 = ap[0], a1 = ap[1];
    f32x4 v0 = a0, v1 = a1;
    if (ct) {
      const G f32x4 *cp = (const G f32x4 *)(ct + e0);
      v0 = a0 + cp[0] * ws;
      v1 = a1 + cp[1] * ws;
      G f32x4 *rp = (G f32x4 *)(rnt + s * HC_N + e0);
      rp[0] = v0;
      rp[1] = v1;
    }
    float ss = v0.x * v0.x + v0.y * v0.y + v0.z * v0.z + v0.w * v0.w
             + v1.x * v1.x + v1.y * v1.y + v1.z * v1.z + v1.w * v1.w;
    ss = wave_sum_all(ss);
    if (l == 0u) xt8_da[0][wv] = ss;
    lbarrier();
    const float tot = ((xt8_da[0][0] + xt8_da[0][1]) + (xt8_da[0][2] + xt8_da[0][3]))
                    + ((xt8_da[0][4] + xt8_da[0][5]) + (xt8_da[0][6] + xt8_da[0][7]));
    const float r = 1.0f / __builtin_sqrtf(tot * (1.0f / (float)HC_N) + eps);
    if (t0 == 0u) xnt[s] = r;

    const G f32x4 *np = (const G f32x4 *)(nw + s * HC_N + e0);
    const f32x4 y0 = (v0 * r) * np[0];
    const f32x4 y1 = (v1 * r) * np[1];

    float am = __builtin_fmaxf(__builtin_fmaxf(__builtin_fabsf(y0.x), __builtin_fabsf(y0.y)),
                               __builtin_fmaxf(__builtin_fabsf(y0.z), __builtin_fabsf(y0.w)));
    am = __builtin_fmaxf(am, __builtin_fmaxf(__builtin_fmaxf(__builtin_fabsf(y1.x), __builtin_fabsf(y1.y)),
                                             __builtin_fmaxf(__builtin_fabsf(y1.z), __builtin_fabsf(y1.w))));
    am = __builtin_fmaxf(am, I2F(__builtin_amdgcn_update_dpp(F2I(am), F2I(am), 0xB1, 0xF, 0xF, false)));
    am = __builtin_fmaxf(am, I2F(__builtin_amdgcn_update_dpp(F2I(am), F2I(am), 0x4E, 0xF, 0xF, false)));
    const float d = am / 127.0f;
    const float inv_d = d != 0.0f ? (1.0f / d) : 0.0f;

    int q0 = (int)__builtin_roundf(y0.x * inv_d); q0 = q0 > 127 ? 127 : (q0 < -127 ? -127 : q0);
    int q1 = (int)__builtin_roundf(y0.y * inv_d); q1 = q1 > 127 ? 127 : (q1 < -127 ? -127 : q1);
    int q2 = (int)__builtin_roundf(y0.z * inv_d); q2 = q2 > 127 ? 127 : (q2 < -127 ? -127 : q2);
    int q3 = (int)__builtin_roundf(y0.w * inv_d); q3 = q3 > 127 ? 127 : (q3 < -127 ? -127 : q3);
    int q4 = (int)__builtin_roundf(y1.x * inv_d); q4 = q4 > 127 ? 127 : (q4 < -127 ? -127 : q4);
    int q5 = (int)__builtin_roundf(y1.y * inv_d); q5 = q5 > 127 ? 127 : (q5 < -127 ? -127 : q5);
    int q6 = (int)__builtin_roundf(y1.z * inv_d); q6 = q6 > 127 ? 127 : (q6 < -127 ? -127 : q6);
    int q7 = (int)__builtin_roundf(y1.w * inv_d); q7 = q7 > 127 ? 127 : (q7 < -127 ? -127 : q7);

    const u32 lo4 = ((u32)(u8)(i8)q0) | (((u32)(u8)(i8)q1) << 8) | (((u32)(u8)(i8)q2) << 16) | (((u32)(u8)(i8)q3) << 24);
    const u32 hi4 = ((u32)(u8)(i8)q4) | (((u32)(u8)(i8)q5) << 8) | (((u32)(u8)(i8)q6) << 16) | (((u32)(u8)(i8)q7) << 24);
    const unsigned long long pack8 = ((unsigned long long)hi4 << 32) | (unsigned long long)lo4;
    const u32 sb = s * 64u + b;
    *(G unsigned long long *)(xqt + sb * 32u + 8u * ii) = pack8;

    u32 asum = (u32)(q0 + q1 + q2 + q3 + q4 + q5 + q6 + q7);
    asum += (u32)__builtin_amdgcn_update_dpp((int)asum, (int)asum, 0xB1, 0xF, 0xF, false);
    asum += (u32)__builtin_amdgcn_update_dpp((int)asum, (int)asum, 0x4E, 0xF, 0xF, false);
    if (ii == 0u) ((G float *)(xqt + 32u * 256u))[sb] = d;
    if (ii == 1u) ((G u32 *)(xqt + 36u * 256u))[sb] = asum;

    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
    barrier();
    if (t0 == 0u) __scoped_atomic_fetch_add(&cnt[0], 1u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
  } else if (has0) {
    /* Overlap 1.15 MB of hc_down weight fetches directly behind hc_norm_rn_f4_s! */
    w00a = GX_WLD(rwa + nb_0 * 8u); w01a = GX_WLD(rwa + nb_0 * 8u + 4u);
    w10a = GX_WLD(rwa + nb_1 * 8u); w11a = GX_WLD(rwa + nb_1 * 8u + 4u);
    w00b = GX_WLD(rwb + nb_0 * 8u); w01b = GX_WLD(rwb + nb_0 * 8u + 4u);
    w10b = GX_WLD(rwb + nb_1 * 8u); w11b = GX_WLD(rwb + nb_1 * 8u + 4u);
    s0ha = rsa[nb_0]; s1ha = rsa[nb_1]; s0hb = rsb[nb_0]; s1hb = rsb[nb_1];
  }

  /* Wait for all 4*T hc_norm WGs; 68th WG atomically resets cnt[0] & cnt[1] (zero trailing global sync!). */
  if (t0 == 0u) {
    while (__scoped_atomic_load_n(&cnt[0], __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE) < n_norm)
      __builtin_amdgcn_s_sleep(1);
    if (__scoped_atomic_fetch_add(&cnt[1], 1u, __ATOMIC_ACQ_REL, __MEMORY_SCOPE_DEVICE) == 67u) {
      __scoped_atomic_store_n(&cnt[0], 0u, __ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
      __scoped_atomic_store_n(&cnt[1], 0u, __ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
    }
  }
  barrier();
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");

  /* Issue WGs 0..n_norm-1 weights BEFORE xq LDS staging so DRAM overlaps L2 xq loads! */
  if (wg < n_norm && has0) {
    w00a = GX_WLD(rwa + nb_0 * 8u); w01a = GX_WLD(rwa + nb_0 * 8u + 4u);
    w10a = GX_WLD(rwa + nb_1 * 8u); w11a = GX_WLD(rwa + nb_1 * 8u + 4u);
    w00b = GX_WLD(rwb + nb_0 * 8u); w01b = GX_WLD(rwb + nb_0 * 8u + 4u);
    w10b = GX_WLD(rwb + nb_1 * 8u); w11b = GX_WLD(rwb + nb_1 * 8u + 4u);
    s0ha = rsa[nb_0]; s1ha = rsa[nb_1]; s0hb = rsb[nb_0]; s1hb = rsb[nb_1];
  }
  __builtin_amdgcn_sched_barrier(0);

  /* Stage 64-block slice of xq into 18,432 B LDS (overlaps with in-flight 8x GX_WLD!) */
  if (wv < T) {
    const G u8 *xt = xq + (unsigned long)wv * qs_str;
    const G u32 *aw = (const G u32 *)xt;
    const G float *da = (const G float *)(xt + 32u * nb);
    const u32 i0 = b_base + l, i1 = b_base + 32u + l;
    xt8_a0[wv][l] = *(const G u32x4 *)(aw + i0 * 8u);
    xt8_a1[wv][l] = *(const G u32x4 *)(aw + i0 * 8u + 4u);
    xt8_da[wv][l] = da[i0];
    xt8_a0[wv][l + 32u] = *(const G u32x4 *)(aw + i1 * 8u);
    xt8_a1[wv][l + 32u] = *(const G u32x4 *)(aw + i1 * 8u + 4u);
    xt8_da[wv][l + 32u] = da[i1];
  }
  lbarrier();

  if (has0) {
#pragma clang fp contract(off)
    const float m0a = (float)s0ha, m1a = (float)s1ha, m0b = (float)s0hb, m1b = (float)s1hb;
    const unsigned long pbase = ((unsigned long)rg * ks + kidx) * 128ul + (unsigned long)(wv * 2u);
#pragma unroll
    for (u32 t = 0u; t < 8u; t++) {
      if (t >= T) break;
      const u32x4 a0 = xt8_a0[t][l], a1 = xt8_a1[t][l];
      const u32x4 b0v = xt8_a0[t][l + 32u], b1v = xt8_a1[t][l + 32u];
      const float d_0 = xt8_da[t][l], d_1 = xt8_da[t][l + 32u];
      u32 d0a = ie_dot4_ss(0u, w00a.x, a0.x), d0b = ie_dot4_ss(0u, w00b.x, a0.x);
      d0a = ie_dot4_ss(d0a, w00a.y, a0.y); d0b = ie_dot4_ss(d0b, w00b.y, a0.y);
      d0a = ie_dot4_ss(d0a, w00a.z, a0.z); d0b = ie_dot4_ss(d0b, w00b.z, a0.z);
      d0a = ie_dot4_ss(d0a, w00a.w, a0.w); d0b = ie_dot4_ss(d0b, w00b.w, a0.w);
      d0a = ie_dot4_ss(d0a, w01a.x, a1.x); d0b = ie_dot4_ss(d0b, w01b.x, a1.x);
      d0a = ie_dot4_ss(d0a, w01a.y, a1.y); d0b = ie_dot4_ss(d0b, w01b.y, a1.y);
      d0a = ie_dot4_ss(d0a, w01a.z, a1.z); d0b = ie_dot4_ss(d0b, w01b.z, a1.z);
      d0a = ie_dot4_ss(d0a, w01a.w, a1.w); d0b = ie_dot4_ss(d0b, w01b.w, a1.w);
      float va = 0.0f + (m0a * d_0) * (float)(int)d0a;
      float vb = 0.0f + (m0b * d_0) * (float)(int)d0b;
      u32 d1a = ie_dot4_ss(0u, w10a.x, b0v.x), d1b = ie_dot4_ss(0u, w10b.x, b0v.x);
      d1a = ie_dot4_ss(d1a, w10a.y, b0v.y); d1b = ie_dot4_ss(d1b, w10b.y, b0v.y);
      d1a = ie_dot4_ss(d1a, w10a.z, b0v.z); d1b = ie_dot4_ss(d1b, w10b.z, b0v.z);
      d1a = ie_dot4_ss(d1a, w10a.w, b0v.w); d1b = ie_dot4_ss(d1b, w10b.w, b0v.w);
      d1a = ie_dot4_ss(d1a, w11a.x, b1v.x); d1b = ie_dot4_ss(d1b, w11b.x, b1v.x);
      d1a = ie_dot4_ss(d1a, w11a.y, b1v.y); d1b = ie_dot4_ss(d1b, w11b.y, b1v.y);
      d1a = ie_dot4_ss(d1a, w11a.z, b1v.z); d1b = ie_dot4_ss(d1b, w11b.z, b1v.z);
      d1a = ie_dot4_ss(d1a, w11a.w, b1v.w); d1b = ie_dot4_ss(d1b, w11b.w, b1v.w);
      const float vt0 = wave_tree_f(va + (m1a * d_1) * (float)(int)d1a);
      const float vt1 = wave_tree_f(vb + (m1b * d_1) * (float)(int)d1b);
      if (l == 0u) {
        part[pbase + (unsigned long)t * 16ul] = vt0;
        if (has1) part[pbase + (unsigned long)t * 16ul + 1ul] = vt1;
      }
      __builtin_amdgcn_sched_barrier(0);
    }
  }
  if (!moe_arrive(&cnt[2u + rg], ks)) return;
  if (t0 < 128u) {
    const u32 t = t0 >> 4, rm = t0 & 15u, r = rg * 16u + rm;
    if (t < T && r < rows) {
      const unsigned long rbase = (unsigned long)rg * ks * 128ul + (unsigned long)t * 16ul + rm;
      float sum = 0.0f;
      for (u32 s = 0u; s < ks; s++) sum += part[rbase + (unsigned long)s * 128ul];
      y[(unsigned long)t * ys + r] = sum;
    }
  }
}

KERNEL ie_hc_post(const G float *lo, float sescale, const G u32 *qw, const G f16 *qs, const G float *xn,
                  G float *mixed, G u8 *mq, float mescale, u32 n) {
  const u32 t0 = tid(), wid = t0 >> 5, l = lane();
  const u32 s = l >> 3, jb = l & 7u, nb = 8u, d0 = wgid() * 32u + wid * 4u;
  u32x4 w0[4], w1[4];
  float sw[4], xv[4][4];
  for (u32 k = 0; k < 4u; k++) {
    const u32 r = s * n + d0 + k;
    const G u32 *wp = qw + ie_q8_dst_word(r, jb, 0u, nb);
    w0[k] = *(const G u32x4 *)wp;
    w1[k] = *(const G u32x4 *)(wp + 4u);
    sw[k] = (float)qs[ie_q8_dst_scale(r, jb, nb)];
    for (u32 st = 0; st < 4u; st++) xv[k][st] = xn[st * n + d0 + k];
  }
  {
    const float v = lo[t0] * sescale;
    const float yv = v / (1.0f + __builtin_expf(-v));
    hc_quant_lds(yv, t0 >> 5);
  }
  lbarrier();
  const LDSP u32 *ap = hc_xq + jb * 8u;
  const u32 av[8] = {ap[0], ap[1], ap[2], ap[3], ap[4], ap[5], ap[6], ap[7]};
  const float da = hc_xd[jb];
  for (u32 k = 0; k < 4u; k++) {
    const u32 wq[8] = {w0[k].x, w0[k].y, w0[k].z, w0[k].w, w1[k].x, w1[k].y, w1[k].z, w1[k].w};
    const Mem qm = {wq}, am = {av};
    const int dot = (int)ie_q8q8_block(qm, 0u, am, 0u);
    const float sc = sw[k] * da;
    float g = 0.0f;
    g += sc * (float)dot;
    g += shfl_xor_f(g, 4u);
    g += shfl_xor_f(g, 2u);
    g += shfl_xor_f(g, 1u);
    float acc = 0.0f;
    for (u32 st = 0; st < 4u; st++) {
      const float gs = I2F(__builtin_amdgcn_readlane(F2I(g), (int)(8u * st)));
      acc += xv[k][st] * sigmoidf(gs);
    }
    if (l == k) hc_mx[wid * 4u + k] = acc * mescale;
  }
  lbarrier();
  if (wid == 0u) {
    const float v = hc_mx[l];
    mixed[wgid() * 32u + l] = v;
    if (mq) quant_wave(v, wgid(), mq, n >> 5);
  }
}

/* Grid-stride nontemporal ie_hc_post (default 20 WGs = 1/WGP, bitwise identical to ie_hc_post). */
static LDS float hc_mx_db[2][32];
KERNEL ie_hc_post_x(const G float *lo, float sescale, const G u32 *qw, const G f16 *qs, const G float *xn,
                    G float *mixed, G u8 *mq, float mescale, u32 n, G unsigned long *pfc) {
  if (pfc && wgid() == 0u && tid() == 0u) __atomic_store_n(pfc, (unsigned long)qw, __ATOMIC_RELAXED);
  const u32 t0 = tid(), wid = t0 >> 5, l = lane();
  const u32 s = l >> 3, jb = l & 7u, nb = 8u;
  const u32 ntiles = n >> 5, gstep = ngroups_x();
  const u32 per = (ntiles + gstep - 1u) / gstep;
  const u32 g0 = wgid() * per, g1 = g0 + per < ntiles ? g0 + per : ntiles;
  u32x4 w0[4], w1[4];
  float sw[4], xv[4];
  if (g0 < g1) {
    const u32 d0 = g0 * 32u + wid * 4u;
#pragma unroll
    for (u32 k = 0; k < 4u; k++) {
      const u32 r = s * n + d0 + k;
      const G u32 *wp = qw + ie_q8_dst_word(r, jb, 0u, nb);
      w0[k] = GX_WLD(wp);
      w1[k] = GX_WLD(wp + 4u);
      sw[k] = (float)qs[ie_q8_dst_scale(r, jb, nb)];
      xv[k] = xn[r];
    }
  }
  {
    const float v = lo[t0] * sescale;
    const float yv = v / (1.0f + __builtin_expf(-v));
    hc_quant_lds(yv, t0 >> 5);
  }
  lbarrier();
  const LDSP u32 *ap = hc_xq + jb * 8u;
  const u32 av[8] = {ap[0], ap[1], ap[2], ap[3], ap[4], ap[5], ap[6], ap[7]};
  const float da = hc_xd[jb];
  const Mem am = {av};
  u32 buf = 0u;
  for (u32 g = g0; g < g1; g++) {
    if (g > g0) {
      const u32 d0 = g * 32u + wid * 4u;
#pragma unroll
      for (u32 k = 0; k < 4u; k++) {
        const u32 r = s * n + d0 + k;
        const G u32 *wp = qw + ie_q8_dst_word(r, jb, 0u, nb);
        w0[k] = GX_WLD(wp);
        w1[k] = GX_WLD(wp + 4u);
        sw[k] = (float)qs[ie_q8_dst_scale(r, jb, nb)];
        xv[k] = xn[r];
      }
    }
#pragma unroll
    for (u32 k = 0; k < 4u; k++) {
      const u32 wq[8] = {w0[k].x, w0[k].y, w0[k].z, w0[k].w, w1[k].x, w1[k].y, w1[k].z, w1[k].w};
      const Mem qm = {wq};
      const int dot = (int)ie_q8q8_block(qm, 0u, am, 0u);
      const float sc = sw[k] * da;
      float gv = 0.0f;
      gv += sc * (float)dot;
      gv += shfl_xor_f(gv, 4u);
      gv += shfl_xor_f(gv, 2u);
      gv += shfl_xor_f(gv, 1u);
      float acc = 0.0f;
#pragma unroll
      for (u32 st = 0; st < 4u; st++) {
        const float gs = I2F(__builtin_amdgcn_readlane(F2I(gv), (int)(8u * st)));
        const float xs = I2F(__builtin_amdgcn_readlane(F2I(xv[k]), (int)(8u * st)));
        acc += xs * sigmoidf(gs);
      }
      if (l == k) hc_mx_db[buf][wid * 4u + k] = acc * mescale;
    }
    lbarrier();
    if (wid == 0u) {
      const float v = hc_mx_db[buf][l];
      mixed[g * 32u + l] = v;
      if (mq) quant_wave(v, g, mq, ntiles);
    }
    buf ^= 1u;
  }
}

/* PLE signed-sqrt per-stream gate: grid (nh, T), block 256. */
KERNEL ie_ple_gate(const G float *a, const G float *c, const G float *val, G float *b, u32 n, u32 nh, u32 as, u32 cs, u32 vs, u32 bs) {
  const u32 s = wgid(), t0 = tid(), wid = t0 >> 5, l = lane();
  if (s >= nh) return;
  a = TOKC(a, as) + s * n;
  c = TOKC(c, cs) + s * n;
  val = TOKC(val, vs);
  b = TOK(b, bs) + s * n;
  float acc = 0.0f;
  for (u32 d = t0; d < n; d += NT) acc += a[d] * c[d];
  acc = wave_sum_all(acc);
  if (l == 0u) q4_red[wid] = acc;
  lbarrier();
  float dot = 0.0f;
  for (u32 k = 0; k < 8u; k++) dot += q4_red[k];
  dot *= 1.0f / __builtin_sqrtf((float)n);
  const float ad = __builtin_fabsf(dot);
  const float mag = __builtin_sqrtf(ad > 1e-6f ? ad : 1e-6f);
  const float sg = sigmoidf(dot > 0.0f ? mag : dot < 0.0f ? -mag : 0.0f);
  for (u32 d = t0; d < n; d += NT) b[d] = val[d] * sg;
}

/* PLE dilated causal depthwise conv1d (kern=4, dilation=dil) + SiLU + res + gated: grid ((n+255)/256, 1), block 256. */
KERNEL ie_ple_conv(const G float *a, const G float *c, const G float *res, const G float *w, G float *ring, G float *b,
                   u32 n, u32 dil, u32 pos, u32 T, u32 as, u32 cs, u32 rs, u32 bs) {
  const u32 ch = wgid() * NT + tid();
  if (ch >= n) return;
  const float w0 = w[ch * 4u + 0u], w1 = w[ch * 4u + 1u], w2 = w[ch * 4u + 2u], w3 = w[ch * 4u + 3u];
  for (u32 t = 0; t < T; t++) {
    const u32 p = pos + t;
    float x[4];
    for (u32 k = 0; k < 4u; k++) {
      const u32 lag = (3u - k) * dil;
      if (lag == 0u) x[k] = a[(unsigned long)t * as + ch];
      else if (t >= lag) x[k] = a[(unsigned long)(t - lag) * as + ch];
      else if (p >= lag) x[k] = ring[(unsigned long)((p - lag) & 31u) * n + ch];
      else x[k] = 0.0f;
    }
    const float acc = w0 * x[0] + w1 * x[1] + w2 * x[2] + w3 * x[3];
    const float cv = acc / (1.0f + __builtin_expf(-acc));
    b[(unsigned long)t * bs + ch] = res[(unsigned long)t * rs + ch] + c[(unsigned long)t * cs + ch] + cv;
  }
  const u32 t0 = T > 32u ? T - 32u : 0u;
  for (u32 t = t0; t < T; t++)
    ring[(unsigned long)((pos + t) & 31u) * n + ch] = a[(unsigned long)t * as + ch];
}
/* Tree-aware PLE dilated causal depthwise conv1d (kern=4, dilation=dil) + SiLU + res + gated: grid ((n+255)/256, 1), block 256. */
KERNEL ie_ple_conv_tr(const G float *a, const G float *c, const G float *res, const G float *w, G float *ring, G float *b,
                      u32 n, u32 dil, u32 pos, u32 T, u32 as, u32 cs, u32 rs, u32 bs, const G u8 *tr) {
  const u32 ch = wgid() * NT + tid();
  if (ch >= n) return;
  const float w0 = w[ch * 4u + 0u], w1 = w[ch * 4u + 1u], w2 = w[ch * 4u + 2u], w3 = w[ch * 4u + 3u];
  for (u32 t = 0; t < T; t++) {
    const u32 dep = tr[TR_DEP + t];
    const u32 p = pos + dep;
    float x[4];
    for (u32 k = 0; k < 4u; k++) {
      const u32 lag = (3u - k) * dil;
      if (lag == 0u) x[k] = a[(unsigned long)t * as + ch];
      else if (lag <= dep) x[k] = a[(unsigned long)tr[TR_PATH + 16u * t + (dep - lag)] * as + ch];
      else if (p >= lag) x[k] = ring[(unsigned long)((p - lag) & 31u) * n + ch];
      else x[k] = 0.0f;
    }
    const float acc = w0 * x[0] + w1 * x[1] + w2 * x[2] + w3 * x[3];
    const float cv = acc / (1.0f + __builtin_expf(-acc));
    b[(unsigned long)t * bs + ch] = res[(unsigned long)t * rs + ch] + c[(unsigned long)t * cs + ch] + cv;
  }
  for (u32 t = 0; t < T; t++)
    ring[(unsigned long)((pos + t) & 31u) * n + ch] = a[(unsigned long)t * as + ch];
}

/* Mean-pool nh HC streams [T][nh * n] -> [T][n] (optional IE_DF_TAP=0 target-layer feature tap). */
KERNEL ie_hc_mean(const G float *a, G float *b, u32 n, u32 nh, u32 as, u32 bs) {
  const u32 d = wgid() * NT + tid(), t = tokid();
  if (d >= n) return;
  const float inv = 1.0f / (float)nh;
  float s = 0.0f;
  for (u32 h = 0; h < nh; h++) s += a[(unsigned long)t * as + (unsigned long)h * n + d];
  b[(unsigned long)t * bs + d] = s * inv;
}
#endif /* !IE_MEGA */
