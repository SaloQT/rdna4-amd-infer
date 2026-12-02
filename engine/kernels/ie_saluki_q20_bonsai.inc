/* ============================================================================
 * Ternary Bonsai 2.5 (Q2_0 + Hadamard block 1024) RDNA4 Kernels (gfx1201)
 *   1. ie_saluki_q20_r4_t4            : T = 2..4 verify / MTP frontier, 4 rows/wave,
 *                                       b128 saddr+voffset + DPP scale + t-outer dot,
 *                                       4,608 B LDS (8 WGs/WGP), 0 spills, bitwise-exact.
 *   2. ie_saluki_q20_r4_t8            : T = 5..8 verify, 4 rows/wave (32 rows/WG),
 *                                       b128 saddr+voffset + DPP scale + t-outer dot,
 *                                       9,216 B LDS (6 WGs/WGP), 0 spills, bitwise-exact.
 *   3. ie_saluki_q20_r2_t16           : T = 9..16 verify, 2 rows/wave (16 rows/WG),
 *                                       b128 saddr+voffset + DPP scale + t-outer dot,
 *                                       18,432 B LDS (3 WGs/WGP), 0 spills, bitwise-exact.
 *   4. ie_saluki_gemm_rq128_q20       : T >= 17 WMMA matrix-core prefill (128x128 db64,
 *                                       adaptive 1-pass A-only when T_rem <= 64),
 *                                       18,432 B LDS (3 WGs/WGP), 0 spills.
 *   5. ie_saluki_hadq_1024            : hbs == 1024 2D 32x32 warp-butterfly FWHT + Q8,
 *                                       4,224 B LDS (8 WGs/WGP), 2 barriers, bitwise-exact.
 *   6. ie_saluki_rmsnorm_hadq_1024    : Fused [OP_RMSNORM, OP_HADQ(1024)] in 1 launch,
 *                                       4,256 B LDS (8 WGs/WGP), bitwise-exact.
 *   7. ie_saluki_swiglu_hadq_1024     : Fused [OP_SWIGLU, OP_HADQ(1024)] in 1 launch,
 *                                       4,224 B LDS (8 WGs/WGP), bitwise-exact.
 * ========================================================================== */

struct __attribute__((packed, aligned(4))) bns_u32x4_p4 { u32x4 v; };
static inline __attribute__((always_inline)) u32x4 bns_ld_u32x4_a4(
    const G u8 *row_s, const u32 off4, const u32 imm_off) {
  return ((const G struct bns_u32x4_p4 *)(row_s + (unsigned long)off4 + (unsigned long)imm_off))->v;
}

static inline __attribute__((always_inline)) u32 bns_q20_s8x4(const u32 byte_val) {
  u32 t = byte_val | (byte_val << 12u);
  __asm__ volatile("" : "+v"(t));
  const u32 c4 = (t | (t << 6u)) & 0x03030303u;
  return __builtin_amdgcn_perm(0u, 0x020100FFu, c4);
}

/* Each 36-byte half-superblock (2 x 18-byte Q2_0 blocks, 4 lanes c = l & 3) is
 * loaded via a single 4-byte-aligned global_load_b128 per lane at byte offsets
 * {0, 8, 16, 20} (strictly inside [0..35], zero out-of-bounds reads). Even lanes
 * (c = 0, 2) convert f16 d -> f32 and broadcast to odd lanes (c = 1, 3) via a
 * 1-cycle DPP quad_perm:[0,0,2,2] (0xA0). */
static inline __attribute__((always_inline)) void bns_q20_unpack_v4(
    const u32x4 v, const u32 c, u32 w8[8], float *d_out) {
#pragma clang fp contract(off)
  const u32 d16_loc = (c & 2u) ? (v.x >> 16u) : (v.x & 0xFFFFu);
  const float d_loc = ie_rq_h2f(d16_loc);
  *d_out = I2F(__builtin_amdgcn_update_dpp(0, F2I(d_loc), 0xA0, 0xF, 0xF, true));
  const u32 a01 = __builtin_amdgcn_alignbit(v.y, v.x, 16u);
  const u32 a12 = __builtin_amdgcn_alignbit(v.z, v.y, 16u);
  const u32 q0 = (c < 2u) ? a01 : ((c == 2u) ? v.y : v.z);
  const u32 q1 = (c < 2u) ? a12 : ((c == 2u) ? v.z : v.w);
#pragma unroll
  for (u32 g = 0; g < 4u; g++) w8[g] = bns_q20_s8x4(ie_byte(q0, g));
#pragma unroll
  for (u32 g = 0; g < 4u; g++) w8[4u + g] = bns_q20_s8x4(ie_byte(q1, g));
}

static inline __attribute__((always_inline)) void bns_q20_dot4_rows(
    const u32 ntok, const u32 w8[4][8], const float d[4],
    const LDSP u32 *lx, const LDSP float *ldav, const u32 l, float a[4][8]) {
#pragma clang fp contract(off)
#pragma unroll
  for (u32 t = 0; t < ntok; t++) {
    const u32 base = t * 256u + l;
    const float dav = ldav[t * 32u + l];
    const u32 x0 = lx[base + 0u],   x1 = lx[base + 32u];
    const u32 x2 = lx[base + 64u],  x3 = lx[base + 96u];
    const u32 x4 = lx[base + 128u], x5 = lx[base + 160u];
    const u32 x6 = lx[base + 192u], x7 = lx[base + 224u];
#pragma unroll
    for (u32 k = 0; k < 4u; k++) {
      u32 idot = ie_dot4_ss(0u, w8[k][0], x0);
      idot = ie_dot4_ss(idot, w8[k][1], x1);
      idot = ie_dot4_ss(idot, w8[k][2], x2);
      idot = ie_dot4_ss(idot, w8[k][3], x3);
      idot = ie_dot4_ss(idot, w8[k][4], x4);
      idot = ie_dot4_ss(idot, w8[k][5], x5);
      idot = ie_dot4_ss(idot, w8[k][6], x6);
      idot = ie_dot4_ss(idot, w8[k][7], x7);
      a[k][t] += d[k] * (dav * (float)(int)idot);
    }
    __builtin_amdgcn_sched_barrier(0);
  }
}

static inline __attribute__((always_inline)) void bns_q20_r4_run(
    const u32 ntok, const G u8 *q, const G u8 *xq, G float *y,
    const u32 rows, const u32 nb, const u32 T,
    const G float *bias, const G float *res,
    const u32 xs, const u32 ys, const u32 rs,
    const G u32 *row_map, LDSP u32 *lx, LDSP float *ldav) {
#pragma clang fp contract(off)
  const u32 wv = (u32)__builtin_amdgcn_readfirstlane(tid() >> 5);
  const u32 r0 = ie_gemv_row(wgid(), wv) * 4u, l = lane();
  const u32 mb = nb >> 3u;
  const G u8 *row[4];
#pragma unroll
  for (u32 k = 0; k < 4u; k++) {
    const u32 rr = (r0 + k < rows) ? (r0 + k) : 0u;
    const u32 pr = row_map ? row_map[rr] : rr;
    row[k] = tr8_uniform(q + (unsigned long)pr * mb * IE_RQ_Q2_0_BS);
  }
  const u32 ts = wv < T ? wv : 0u;
  const G u8 *xw = tr8_uniform(xq + (unsigned long)ts * xs);
  float a[4][8];
#pragma unroll
  for (u32 k = 0; k < 4u; k++)
#pragma unroll
    for (u32 t = 0; t < 8u; t++) a[k][t] = 0.0f;

  const u32 c = l & 3u;
  u32 off4 = (l >> 2u) * 36u + ((c == 3u) ? 20u : (8u * c));
  u32 xo = 32u * l, dao = 32u * nb + 4u * l;
  const u32 nb32 = nb & ~31u;

  if (nb32 > 0u) {
    u32x4 vc[4];
#pragma unroll
    for (u32 k = 0; k < 4u; k++) vc[k] = bns_ld_u32x4_a4(row[k], off4, 0u);
    __asm__ volatile("" : "+v"(vc[0]), "+v"(vc[1]), "+v"(vc[2]), "+v"(vc[3]));

    for (u32 b0 = 0; b0 + 32u < nb32; b0 += 32u) {
      if (wv < ntok) r10_v_r4lds_stage_x(xw, xo, dao, lx, ldav, wv, l);
      lbarrier();
      u32 w8[4][8]; float d[4];
#pragma unroll
      for (u32 k = 0; k < 4u; k++) bns_q20_unpack_v4(vc[k], c, w8[k], &d[k]);
      u32x4 vn[4];
#pragma unroll
      for (u32 k = 0; k < 4u; k++) vn[k] = bns_ld_u32x4_a4(row[k], off4, 288u);
      __builtin_amdgcn_sched_barrier(0);
      bns_q20_dot4_rows(ntok, w8, d, lx, ldav, l, a);
      lbarrier();
#pragma unroll
      for (u32 k = 0; k < 4u; k++) vc[k] = vn[k];
      off4 += 288u;
      xo += 1024u; dao += 128u;
    }

    if (wv < ntok) r10_v_r4lds_stage_x(xw, xo, dao, lx, ldav, wv, l);
    lbarrier();
    {
      u32 w8[4][8]; float d[4];
#pragma unroll
      for (u32 k = 0; k < 4u; k++) bns_q20_unpack_v4(vc[k], c, w8[k], &d[k]);
      bns_q20_dot4_rows(ntok, w8, d, lx, ldav, l, a);
    }
    off4 += 288u;
    xo += 1024u; dao += 128u;
  }

  if (nb32 < nb) {
    if (nb32 > 0u) lbarrier();
    if (wv < ntok && nb32 + l < nb) r10_v_r4lds_stage_x(xw, xo, dao, lx, ldav, wv, l);
    lbarrier();
    if (nb32 + l < nb) {
      u32 w8[4][8]; float d[4];
#pragma unroll
      for (u32 k = 0; k < 4u; k++)
        bns_q20_unpack_v4(bns_ld_u32x4_a4(row[k], off4, 0u), c, w8[k], &d[k]);
      bns_q20_dot4_rows(ntok, w8, d, lx, ldav, l, a);
    }
  }

  float o[4];
#pragma unroll
  for (u32 k = 0; k < 4u; k++) {
    o[k] = 0.0f;
#pragma unroll
    for (u32 t = 0; t < ntok; t++) {
      const float sv = I2F(__builtin_amdgcn_readlane(F2I(wave_tree_f(a[k][t])), 0));
      if (l == t) o[k] = sv;
    }
  }
  if (l < T) {
    const G float *rt = res ? (const G float *)((const G u8 *)res + (unsigned long)l * rs) : res;
    G float *yt = (G float *)((G u8 *)y + (unsigned long)l * ys);
#pragma unroll
    for (u32 k = 0; k < 4u; k++) if (bias && r0 + k < rows) o[k] = o[k] + bias[r0 + k];
#pragma unroll
    for (u32 k = 0; k < 4u; k++) if (rt && r0 + k < rows) o[k] = rt[r0 + k] + o[k];
#pragma unroll
    for (u32 k = 0; k < 4u; k++) if (r0 + k < rows) yt[r0 + k] = o[k];
  }
}

KERNEL ie_saluki_q20_r4_t1(const G u8 *q, const G u8 *xq, G float *y, u32 rows, u32 nb, u32 type,
                           const G float *bias, const G float *res, const G float *nw, G float *ny,
                           G u8 *nq, float eps, G u32 *count, u32 xs, u32 ys, u32 rs,
                           const G u32 *row_map) {
#pragma clang fp contract(off)
  (void)type; (void)nw; (void)ny; (void)nq; (void)eps; (void)count;
  const u32 wg_r0 = 32u * wgid();
  if (wg_r0 >= rows || (nb & 7u) != 0u || nb > (1u << 20)) return;
  static LDS u32 lx[1u * 8u * 32u] __attribute__((aligned(128)));
  static LDS float ldav[1u * 32u] __attribute__((aligned(128)));
  const G u8 *xt = TOKC(xq, xs);
  G float *yt = TOK(y, ys);
  const G float *rt = res ? (const G float *)((const G u8 *)res + (unsigned long)tokid() * rs) : res;
  bns_q20_r4_run(1u, q, xt, yt, rows, nb, 1u, bias, rt, 0u, 0u, 0u, row_map, lx, ldav);
}

KERNEL ie_saluki_q20_r4_t4(const G u8 *q, const G u8 *xq, G float *y, u32 rows, u32 nb, u32 T,
                           const G float *bias, const G float *res, const G float *nw, G float *ny,
                           G u8 *nq, float eps, G u32 *count, u32 xs, u32 ys, u32 rs,
                           const G u32 *row_map) {
#pragma clang fp contract(off)
  (void)nw; (void)ny; (void)nq; (void)eps; (void)count;
  const u32 wg_r0 = 32u * wgid();
  if (T < 2u || T > 4u || wg_r0 >= rows || (nb & 7u) != 0u || nb > (1u << 20)) return;
  static LDS u32 lx[4u * 8u * 32u] __attribute__((aligned(128)));
  static LDS float ldav[4u * 32u] __attribute__((aligned(128)));
  bns_q20_r4_run(4u, q, xq, y, rows, nb, T, bias, res, xs, ys, rs, row_map, lx, ldav);
}

KERNEL ie_saluki_q20_r4_t8(const G u8 *q, const G u8 *xq, G float *y, u32 rows, u32 nb, u32 T,
                           const G float *bias, const G float *res, const G float *nw, G float *ny,
                           G u8 *nq, float eps, G u32 *count, u32 xs, u32 ys, u32 rs,
                           const G u32 *row_map) {
#pragma clang fp contract(off)
  (void)nw; (void)ny; (void)nq; (void)eps; (void)count;
  const u32 wg_r0 = 32u * wgid();
  if (T < 5u || T > 8u || wg_r0 >= rows || (nb & 7u) != 0u || nb > (1u << 20)) return;
  static LDS u32 lx[8u * 8u * 32u] __attribute__((aligned(128)));
  static LDS float ldav[8u * 32u] __attribute__((aligned(128)));
  bns_q20_r4_run(8u, q, xq, y, rows, nb, T, bias, res, xs, ys, rs, row_map, lx, ldav);
}

static inline __attribute__((always_inline)) void bns_q20_dot2_t16(
    const u32 w8[2][8], const float d[2],
    const LDSP u32 *lx, const LDSP float *ldav, const u32 l, float a[2][16]) {
#pragma clang fp contract(off)
#pragma unroll
  for (u32 t = 0; t < 16u; t++) {
    const u32 base = t * 256u + l;
    const float dav = ldav[t * 32u + l];
    const u32 x0 = lx[base + 0u],   x1 = lx[base + 32u];
    const u32 x2 = lx[base + 64u],  x3 = lx[base + 96u];
    const u32 x4 = lx[base + 128u], x5 = lx[base + 160u];
    const u32 x6 = lx[base + 192u], x7 = lx[base + 224u];
#pragma unroll
    for (u32 k = 0; k < 2u; k++) {
      u32 idot = ie_dot4_ss(0u, w8[k][0], x0);
      idot = ie_dot4_ss(idot, w8[k][1], x1);
      idot = ie_dot4_ss(idot, w8[k][2], x2);
      idot = ie_dot4_ss(idot, w8[k][3], x3);
      idot = ie_dot4_ss(idot, w8[k][4], x4);
      idot = ie_dot4_ss(idot, w8[k][5], x5);
      idot = ie_dot4_ss(idot, w8[k][6], x6);
      idot = ie_dot4_ss(idot, w8[k][7], x7);
      a[k][t] += d[k] * (dav * (float)(int)idot);
    }
    __builtin_amdgcn_sched_barrier(0);
  }
}

KERNEL ie_saluki_q20_r2_t16(const G u8 *q, const G u8 *xq, G float *y, u32 rows, u32 nb, u32 T,
                            const G float *bias, const G float *res, const G float *nw, G float *ny,
                            G u8 *nq, float eps, G u32 *count, u32 xs, u32 ys, u32 rs,
                            const G u32 *row_map) {
#pragma clang fp contract(off)
  (void)nw; (void)ny; (void)nq; (void)eps; (void)count;
  const u32 wg_r0 = 16u * wgid();
  if (T < 9u || T > 16u || wg_r0 >= rows || (nb & 7u) != 0u || nb > (1u << 20)) return;
  static LDS u32 lx[16u * 8u * 32u] __attribute__((aligned(128)));
  static LDS float ldav[16u * 32u] __attribute__((aligned(128)));

  const u32 wv = (u32)__builtin_amdgcn_readfirstlane(tid() >> 5);
  const u32 r0 = ie_gemv_row(wgid(), wv) * 2u, l = lane();
  const u32 mb = nb >> 3u;
  const G u8 *row[2];
#pragma unroll
  for (u32 k = 0; k < 2u; k++) {
    const u32 rr = (r0 + k < rows) ? (r0 + k) : 0u;
    const u32 pr = row_map ? row_map[rr] : rr;
    row[k] = tr8_uniform(q + (unsigned long)pr * mb * IE_RQ_Q2_0_BS);
  }
  const u32 ts1 = (wv + 8u < T) ? (wv + 8u) : 0u;
  const G u8 *xw0 = tr8_uniform(xq + (unsigned long)wv * xs);
  const G u8 *xw1 = tr8_uniform(xq + (unsigned long)ts1 * xs);
  float a[2][16];
#pragma unroll
  for (u32 k = 0; k < 2u; k++)
#pragma unroll
    for (u32 t = 0; t < 16u; t++) a[k][t] = 0.0f;

  const u32 c = l & 3u;
  u32 off4 = (l >> 2u) * 36u + ((c == 3u) ? 20u : (8u * c));
  u32 xo = 32u * l, dao = 32u * nb + 4u * l;
  const u32 nb32 = nb & ~31u;

  if (nb32 > 0u) {
    u32x4 vc[2];
    vc[0] = bns_ld_u32x4_a4(row[0], off4, 0u);
    vc[1] = bns_ld_u32x4_a4(row[1], off4, 0u);
    __asm__ volatile("" : "+v"(vc[0]), "+v"(vc[1]));

    for (u32 b0 = 0; b0 + 32u < nb32; b0 += 32u) {
      r10_v_r4lds_stage_x(xw0, xo, dao, lx, ldav, wv, l);
      r10_v_r4lds_stage_x(xw1, xo, dao, lx, ldav, wv + 8u, l);
      lbarrier();
      u32 w8[2][8]; float d[2];
      bns_q20_unpack_v4(vc[0], c, w8[0], &d[0]);
      bns_q20_unpack_v4(vc[1], c, w8[1], &d[1]);
      u32x4 vn[2];
      vn[0] = bns_ld_u32x4_a4(row[0], off4, 288u);
      vn[1] = bns_ld_u32x4_a4(row[1], off4, 288u);
      __builtin_amdgcn_sched_barrier(0);
      bns_q20_dot2_t16(w8, d, lx, ldav, l, a);
      lbarrier();
      vc[0] = vn[0]; vc[1] = vn[1];
      off4 += 288u;
      xo += 1024u; dao += 128u;
    }

    r10_v_r4lds_stage_x(xw0, xo, dao, lx, ldav, wv, l);
    r10_v_r4lds_stage_x(xw1, xo, dao, lx, ldav, wv + 8u, l);
    lbarrier();
    {
      u32 w8[2][8]; float d[2];
      bns_q20_unpack_v4(vc[0], c, w8[0], &d[0]);
      bns_q20_unpack_v4(vc[1], c, w8[1], &d[1]);
      bns_q20_dot2_t16(w8, d, lx, ldav, l, a);
    }
    off4 += 288u;
    xo += 1024u; dao += 128u;
  }

  if (nb32 < nb) {
    if (nb32 > 0u) lbarrier();
    if (nb32 + l < nb) {
      r10_v_r4lds_stage_x(xw0, xo, dao, lx, ldav, wv, l);
      r10_v_r4lds_stage_x(xw1, xo, dao, lx, ldav, wv + 8u, l);
    }
    lbarrier();
    if (nb32 + l < nb) {
      u32 w8[2][8]; float d[2];
      bns_q20_unpack_v4(bns_ld_u32x4_a4(row[0], off4, 0u), c, w8[0], &d[0]);
      bns_q20_unpack_v4(bns_ld_u32x4_a4(row[1], off4, 0u), c, w8[1], &d[1]);
      bns_q20_dot2_t16(w8, d, lx, ldav, l, a);
    }
  }

  float o[2];
#pragma unroll
  for (u32 k = 0; k < 2u; k++) {
    o[k] = 0.0f;
#pragma unroll
    for (u32 t = 0; t < 16u; t++) {
      const float sv = I2F(__builtin_amdgcn_readlane(F2I(wave_tree_f(a[k][t])), 0));
      if (l == t) o[k] = sv;
    }
  }
  if (l < T) {
    const G float *rt = res ? (const G float *)((const G u8 *)res + (unsigned long)l * rs) : res;
    G float *yt = (G float *)((G u8 *)y + (unsigned long)l * ys);
#pragma unroll
    for (u32 k = 0; k < 2u; k++) if (bias && r0 + k < rows) o[k] = o[k] + bias[r0 + k];
#pragma unroll
    for (u32 k = 0; k < 2u; k++) if (rt && r0 + k < rows) o[k] = rt[r0 + k] + o[k];
#pragma unroll
    for (u32 k = 0; k < 2u; k++) if (r0 + k < rows) yt[r0 + k] = o[k];
  }
}

/* --- WMMA Matrix-Core Prompt Prefill: ie_saluki_gemm_rq128_q20 --- */
static inline __attribute__((always_inline)) void bns_q20_pf_load_hb(const G u8 *hp, u32 u[9]) {
  const u32x4 v0 = r10_pf_ld4(hp + 0u);
  const u32x4 v1 = r10_pf_ld4(hp + 16u);
  u[0] = v0.x; u[1] = v0.y; u[2] = v0.z; u[3] = v0.w;
  u[4] = v1.x; u[5] = v1.y; u[6] = v1.z; u[7] = v1.w;
  u[8] = *(const G u32 *)(hp + 32u);
}

static inline __attribute__((always_inline)) v2i bns_q20_pair16(const u32 w16) {
  const v2i v = {(int)bns_q20_s8x4(w16 & 255u), (int)bns_q20_s8x4((w16 >> 8u) & 255u)};
  return v;
}

static inline __attribute__((always_inline)) void bns_q20_pf_decode_hb(
    const u32 u[9], const LDSP u8 *lx_src, const LDSP float *lsx_src,
    const u32 r16, const u32 h, r10_pf_dc_t dc[4], v2i a0_0[2], v2i a1_0[2], f8 *dx0_0) {
  r10_pf_load_a_pair(lx_src, 0u, 0u, r16, h, a0_0, a1_0);
  *dx0_0 = *(const LDSP f8 *)(lsx_src + 8u * h);
  const float dA = ie_rq_h2f(u[0] & 0xFFFFu);
  const float dB = ie_rq_h2f(u[4] >> 16u);
  const u32 k0_q0 = h ? (u[1] & 0xFFFFu) : (u[0] >> 16u);
  const u32 k0_q1 = h ? (u[2] & 0xFFFFu) : (u[1] >> 16u);
  const u32 k1_q0 = h ? (u[3] & 0xFFFFu) : (u[2] >> 16u);
  const u32 k1_q1 = h ? (u[4] & 0xFFFFu) : (u[3] >> 16u);
  const u32 k2_q0 = h ? (u[5] >> 16u) : (u[5] & 0xFFFFu);
  const u32 k2_q1 = h ? (u[6] >> 16u) : (u[6] & 0xFFFFu);
  const u32 k3_q0 = h ? (u[7] >> 16u) : (u[7] & 0xFFFFu);
  const u32 k3_q1 = h ? (u[8] >> 16u) : (u[8] & 0xFFFFu);
  dc[0].s0 = dA; dc[0].w0 = bns_q20_pair16(k0_q0); dc[0].w1 = bns_q20_pair16(k0_q1);
  dc[1].s0 = dA; dc[1].w0 = bns_q20_pair16(k1_q0); dc[1].w1 = bns_q20_pair16(k1_q1);
  dc[2].s0 = dB; dc[2].w0 = bns_q20_pair16(k2_q0); dc[2].w1 = bns_q20_pair16(k2_q1);
  dc[3].s0 = dB; dc[3].w0 = bns_q20_pair16(k3_q0); dc[3].w1 = bns_q20_pair16(k3_q1);
}

KERNEL ie_saluki_gemm_rq128_q20(const G u8 *q, const G u8 *xq, G u8 *y, u32 rows, u32 nb, u32 T,
                                const G float *bias, const G u8 *res, u32 xs, u32 ys, u32 rs) {
  static LDS u8 lx[2u * 64u * 128u] __attribute__((aligned(16)));
  static LDS float lsx[2u * 4u * 64u] __attribute__((aligned(32)));
  if (T == 0u || rows == 0u || nb < 8u || (nb & 7u) != 0u || !q || !xq || !y) return;
  const u32 ntt = (T + 127u) / 128u, tt = wgid() % ntt, rt = wgid() / ntt;
  const u32 rbase = rt * 128u, tbase = tt * 128u;
  if (rbase >= rows || tbase >= T) return;
  const int has_B = (tbase + 64u < T);
  const u32 t0 = tid(), w = (u32)__builtin_amdgcn_readfirstlane((int)(t0 >> 5u)), l = lane();
  const u32 r16 = l & 15u, h = l >> 4u;
  const int is_s = (w < 2u);
  const u32 r_loc = 16u * w + r16, row = rbase + r_loc, rr = row < rows ? row : rows - 1u;
  const u32 mb = nb >> 3u, nc = 2u * mb;
  const G u8 *rowp = q + (unsigned long)rr * mb * IE_RQ_Q2_0_BS;

  LDSP u8 *lx0 = lx, *lx1 = lx + 64u * 128u;
  LDSP float *lsx0 = lsx, *lsx1 = lsx + 4u * 64u;

  float acc0[4][8], acc1[4][8];
#pragma unroll
  for (u32 j = 0; j < 4u; j++) {
#pragma unroll
    for (u32 v = 0; v < 8u; v++) acc0[j][v] = 0.0f, acc1[j][v] = 0.0f;
  }

  const G u8 *xq_tile = xq + (unsigned long)tbase * xs;
  const G u8 *sx_tile = xq_tile + 32ul * nb;
  const u32 dt_max = T - 1u - tbase;
  u32 xoffA[2], xoffB[2];
#pragma unroll
  for (u32 i = 0; i < 2u; i++) {
    const u32 p = t0 + 256u * i, tk = p >> 3u, c8 = p & 7u;
    const u32 dtA = tk <= dt_max ? tk : dt_max;
    const u32 dtB = 64u + tk <= dt_max ? 64u + tk : dt_max;
    xoffA[i] = dtA * xs + c8 * 16u;
    xoffB[i] = dtB * xs + c8 * 16u;
  }
  const u32 s_tk = t0 & 63u;
  const u32 sxoffA = (s_tk <= dt_max ? s_tk : dt_max) * xs;
  const u32 sxoffB = (64u + s_tk <= dt_max ? 64u + s_tk : dt_max) * xs;

  u32x4 rx[2];
  f32x4 rsx = (f32x4)(0.0f);
#pragma unroll
  for (u32 i = 0; i < 2u; i++) rx[i] = r10_pf_ld4(xq_tile + (unsigned long)xoffA[i]);
  if (is_s) rsx = rq_load_f32x4((const G float *)(sx_tile + (unsigned long)sxoffA));
  u32 cur_u[9];
  bns_q20_pf_load_hb(rowp, cur_u);
  r10_pf_stage_x64(lx0, lsx0, (LDSP u32 *)0, 0, t0, is_s, rx, rsx);
  lbarrier();

  if (has_B) {
#pragma unroll 1
    for (u32 c = 0; c < nc; c++) {
      const u32 kb = 4u * c;
      const G u8 *xq_c = xq_tile + (unsigned long)kb * 32ul;
      const G u8 *sx_c = sx_tile + (unsigned long)kb * 4ul;
#pragma unroll
      for (u32 i = 0; i < 2u; i++) rx[i] = r10_pf_ld4(xq_c + (unsigned long)xoffB[i]);
      if (is_s) rsx = rq_load_f32x4((const G float *)(sx_c + (unsigned long)sxoffB));
      __builtin_amdgcn_sched_barrier(0);

      r10_pf_dc_t xdc[4];
      v2i a0_0[2], a1_0[2];
      f8 dx0_0;
      bns_q20_pf_decode_hb(cur_u, lx0, lsx0, r16, h, xdc, a0_0, a1_0, &dx0_0);
      __builtin_amdgcn_sched_barrier(0);
      r10_pf_apply_dc_body(xdc, lx0, lsx0, r16, h, a0_0, a1_0, dx0_0, acc0);

      r10_pf_stage_x64(lx1, lsx1, (LDSP u32 *)0, 0, t0, is_s, rx, rsx);
      lbarrier();

      const int more = c + 1u < nc;
      r10_pf_load_a_pair(lx1, 0u, 0u, r16, h, a0_0, a1_0);
      dx0_0 = *(const LDSP f8 *)(lsx1 + 8u * h);
      u32 nxt_u[9];
      if (more) {
        const u32 kbn = 4u * (c + 1u);
        const G u8 *xq_n = xq_tile + (unsigned long)kbn * 32ul;
        const G u8 *sx_n = sx_tile + (unsigned long)kbn * 4ul;
#pragma unroll
        for (u32 i = 0; i < 2u; i++) rx[i] = r10_pf_ld4(xq_n + (unsigned long)xoffA[i]);
        if (is_s) rsx = rq_load_f32x4((const G float *)(sx_n + (unsigned long)sxoffA));
        bns_q20_pf_load_hb(rowp + (unsigned long)(c + 1u) * 36ul, nxt_u);
      }
      __builtin_amdgcn_sched_barrier(0);
      r10_pf_apply_dc_body(xdc, lx1, lsx1, r16, h, a0_0, a1_0, dx0_0, acc1);

      if (more) {
        r10_pf_stage_x64(lx0, lsx0, (LDSP u32 *)0, 0, t0, is_s, rx, rsx);
        lbarrier();
#pragma unroll
        for (u32 i = 0; i < 9u; i++) cur_u[i] = nxt_u[i];
      }
    }
  } else {
#pragma unroll 1
    for (u32 c = 0; c < nc; c++) {
      const u32 bf = c & 1u;
      LDSP u8 *lx_cur = bf ? lx1 : lx0, *lx_nxt = bf ? lx0 : lx1;
      LDSP float *lsx_cur = bf ? lsx1 : lsx0, *lsx_nxt = bf ? lsx0 : lsx1;
      const int more = c + 1u < nc;
      u32 nxt_u[9];
      if (more) {
        const u32 kbn = 4u * (c + 1u);
        const G u8 *xq_n = xq_tile + (unsigned long)kbn * 32ul;
        const G u8 *sx_n = sx_tile + (unsigned long)kbn * 4ul;
#pragma unroll
        for (u32 i = 0; i < 2u; i++) rx[i] = r10_pf_ld4(xq_n + (unsigned long)xoffA[i]);
        if (is_s) rsx = rq_load_f32x4((const G float *)(sx_n + (unsigned long)sxoffA));
        bns_q20_pf_load_hb(rowp + (unsigned long)(c + 1u) * 36ul, nxt_u);
      }
      __builtin_amdgcn_sched_barrier(0);
      r10_pf_dc_t xdc[4];
      v2i a0_0[2], a1_0[2];
      f8 dx0_0;
      bns_q20_pf_decode_hb(cur_u, lx_cur, lsx_cur, r16, h, xdc, a0_0, a1_0, &dx0_0);
      __builtin_amdgcn_sched_barrier(0);
      r10_pf_apply_dc_body(xdc, lx_cur, lsx_cur, r16, h, a0_0, a1_0, dx0_0, acc0);
      if (more) {
        r10_pf_stage_x64(lx_nxt, lsx_nxt, (LDSP u32 *)0, 0, t0, is_s, rx, rsx);
        lbarrier();
#pragma unroll
        for (u32 i = 0; i < 9u; i++) cur_u[i] = nxt_u[i];
      }
    }
  }

  if (row >= rows) return;
  const float bval = bias ? bias[row] : 0.0f;
  r10_pf_store_half(y, bias, res, T, ys, rs, row, tbase, h, bval, acc0);
  if (has_B) r10_pf_store_half(y, bias, res, T, ys, rs, row, tbase + 64u, h, bval, acc1);
}

/* --- 2D 32x32 Warp-Butterfly FWHT + Q8 Quantization (hbs == 1024) --- */
static inline __attribute__((always_inline)) float bns_had_step(float val, float other, u32 is_hi) {
#pragma clang fp contract(off)
  return is_hi ? (other - val) : (val + other);
}

static inline __attribute__((always_inline)) float bns_had32_warp(float v, const u32 l) {
#pragma clang fp contract(off)
  v = bns_had_step(v, I2F(__builtin_amdgcn_update_dpp(0, F2I(v), 0xB1, 0xF, 0xF, true)), l & 1u);
  v = bns_had_step(v, I2F(__builtin_amdgcn_update_dpp(0, F2I(v), 0x4E, 0xF, 0xF, true)), l & 2u);
  v = bns_had_step(v, shfl_xor_f(v, 4u),  l & 4u);
  v = bns_had_step(v, shfl_xor_f(v, 8u),  l & 8u);
  v = bns_had_step(v, I2F(__builtin_amdgcn_permlanex16(F2I(v), F2I(v), 0x76543210, 0xfedcba98, false, false)), l & 16u);
  return v;
}

static inline __attribute__((always_inline)) void bns_had1024_cols_quant(
    LDSP float *hq1k, G u8 *q, const u32 n, const float scale, const u32 w, const u32 l) {
#pragma clang fp contract(off)
  lbarrier();
  float cv[4];
#pragma unroll
  for (u32 m = 0; m < 4u; m++) {
    const u32 c = 4u * w + m;
    cv[m] = bns_had32_warp(hq1k[l * 33u + c], l);
  }
#pragma unroll
  for (u32 m = 0; m < 4u; m++) {
    const u32 c = 4u * w + m;
    hq1k[l * 33u + c] = cv[m];
  }
  lbarrier();

  const u32 nb = n >> 5;
#pragma unroll
  for (u32 m = 0; m < 4u; m++) {
    const u32 k = w + 8u * m;
    quant_wave(hq1k[k * 33u + l] * scale, wgid() * 32u + k, q, nb);
  }
}

KERNEL ie_saluki_hadq_1024(const G float *x, const G float *s, G u8 *q, u32 n, u32 hbs, float scale,
                           u32 nk, u32 rep, u32 hd, u32 xs, u32 qs) {
#pragma clang fp contract(off)
  (void)hbs;
  static LDS float hq1k[32][33] __attribute__((aligned(16)));
  x = TOKC(x, xs);
  q = TOK(q, qs);
  const u32 b0 = wgid() * 1024u;
  const u32 w = (u32)__builtin_amdgcn_readfirstlane(tid() >> 5), l = lane();

#pragma unroll
  for (u32 m = 0; m < 4u; m++) {
    const u32 r = w + 8u * m, j = 32u * r + l;
    const float v = x[hadq_src(b0 + j, nk, rep, hd)] * s[b0 + j];
    hq1k[r][l] = bns_had32_warp(v, l);
  }
  bns_had1024_cols_quant(&hq1k[0][0], q, n, scale, w, l);
}

KERNEL ie_saluki_rmsnorm_hadq_1024(const G float *x, const G float *nw, G float *y,
                                   const G float *hs, G u8 *q, u32 n, float eps,
                                   float hscale, u32 xs, u32 ys, u32 qs) {
#pragma clang fp contract(off)
  static LDS float hq1k[32][33] __attribute__((aligned(16)));
  x = TOKC(x, xs);
  y = TOK(y, ys);
  q = TOK(q, qs);

  float ss = 0.0f;
  u32 i0 = tid();
  for (; i0 + 7u * NT < n; i0 += 8u * NT) {
    float v[8];
#pragma unroll
    for (u32 k = 0; k < 8u; k++) v[k] = x[i0 + k * NT];
#pragma unroll
    for (u32 k = 0; k < 8u; k++) ss += v[k] * v[k];
  }
  for (; i0 < n; i0 += NT) ss += x[i0] * x[i0];
  ss = wg_sum(ss);
  const float inv_rms = 1.0f / __builtin_sqrtf(ss / (float)n + eps);

  const u32 b0 = wgid() * 1024u;
  const u32 w = (u32)__builtin_amdgcn_readfirstlane(tid() >> 5), l = lane();
#pragma unroll
  for (u32 m = 0; m < 4u; m++) {
    const u32 r = w + 8u * m, j = 32u * r + l, idx = b0 + j;
    const float yn = x[idx] * inv_rms * nw[idx];
    if (y) y[idx] = yn;
    hq1k[r][l] = bns_had32_warp(yn * hs[idx], l);
  }
  bns_had1024_cols_quant(&hq1k[0][0], q, n, hscale, w, l);
}

KERNEL ie_saluki_swiglu_hadq_1024(const G float *gate, const G float *up, G float *gate_out,
                                  const G float *hs, G u8 *q, u32 n, float hscale,
                                  float cl, u32 gs, u32 qs) {
#pragma clang fp contract(off)
  static LDS float hq1k[32][33] __attribute__((aligned(16)));
  const G float *gt = TOKC(gate, gs);
  const G float *ut = TOKC(up, gs);
  G float *go = gate_out ? TOK(gate_out, gs) : (G float *)0;
  q = TOK(q, qs);

  const u32 b0 = wgid() * 1024u;
  const u32 w = (u32)__builtin_amdgcn_readfirstlane(tid() >> 5), l = lane();
#pragma unroll
  for (u32 m = 0; m < 4u; m++) {
    const u32 r = w + 8u * m, j = 32u * r + l, idx = b0 + j;
    float g = gt[idx], u = ut[idx];
    if (cl > 0.0f) {
      if (g > cl) g = cl;
      if (u > cl) u = cl;
      else if (u < -cl) u = -cl;
    }
    const float sv = g / (1.0f + __builtin_expf(-g)) * u;
    if (go) go[idx] = sv;
    hq1k[r][l] = bns_had32_warp(sv * hs[idx], l);
  }
  bns_had1024_cols_quant(&hq1k[0][0], q, n, hscale, w, l);
}
