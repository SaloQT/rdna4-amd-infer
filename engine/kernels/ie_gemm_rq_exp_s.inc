/* ie_gemm_rq_exp_s.inc -- grouped WMMA prefill GEMMs for the Qwen4 UD-IQ2_S routed experts: IQ2_S gate/up (ie_gemm_rq_exp_iq2s) and
 * IQ3_S down (ie_gemm_rq_exp_iq3s).  Included from ie_kernels.c after ie_gemm_rq_exp_iq3xxs; uses the rq_* helpers of ie_gemm_raw.inc.
 * The summation order reproduces ie_gexp_raw_t bit for bit, which the generic ie_gemm_rq_exp_* template does not.
 *
 * Every output Y[pid * ys + row] is bit-identical to what ie_gexp_raw_t writes for the same (pair, row):
 *   - the per-32-block value v(sb, s) (super-block sb, sub-block s, block b = 8 sb + s) is formed with the SAME float
 *     operations as ie_rq_sub_iq2s_lds / ie_rq_sub_iq3s_lds (contract off): the int8 WMMA dots are exact integers equal
 *     to id0 / id1 / idot, then  da * (dw0 * id0 + dw1 * id1)  resp.  da * (dw * idot);
 *   - the 8 nb values of one output are summed in the fixed tree that ie_gexp_raw_t's lane loop + wave_tree_f imply:
 *     lane l = 8 g + s accumulates blocks l, l + 32, ... i.e. super-blocks g, g + 4, g + 8, ... (from 0.0f, ascending),
 *     then permlanex16 pairs g with g + 2, row_shl 8 pairs g = 0 with g = 1, and row_shl 4 / 2 / 1 pair s with s + 4,
 *     s + 2, s + 1:   S(s) = (a0 + a2) + (a1 + a3),   Y = ((S0 + S4) + (S2 + S6)) + ((S1 + S5) + (S3 + S7))
 *     (a_g = 0.0f folded over the super-blocks of group g; a_g = 0.0f when the group has none, as the raw lane's acc).
 *   The s-major schedule (s = 0, 4, 2, 6, 1, 5, 3, 7; inside each s the super-blocks in g order 0, 2, 1, 3) evaluates
 *   that tree as a post-order walk, so an output needs only ~6 live partial sums.
 * Tile: 128 weight rows (two passes of RQX_R = 64 rows whose raw blocks sit in LDS) x 32 pairs per workgroup; wave w
 * owns rows 16 (w & 3) .. + 15 of the pass and pairs 16 (w >> 2) .. + 15 of the tile (one 16x16 WMMA tile, 8 outputs
 * per lane). Activations: per s one slice (the mb blocks 8 sb + s of 32 tokens) double-buffered in LDS.
 * Grid: x = ceil(rows / 128), y = number of experts (tokid() = expert), exactly as ie_gemm_rq_exp_iq3xxs.
 * Host contract (anything else returns before any memory access or barrier): qw 16-byte aligned, q_bytes % 16 == 0,
 * xdiv != 0, IQ2_S nb in {32, 64}, IQ3_S nb in {16, 32}. */
#define RQX_R 64u                 /* weight rows per LDS pass */
#define RQX_T 32u                 /* pairs per tile */
#define RQX_XS 272u               /* LDS bytes per token row of one s-slice (8 blocks x 32 B + 16 pad: conflict-free b64) */
#define RQX_WB (RQX_R * 8u * 82u) /* 41,984 B: 64 rows x 8 IQ2_S super-blocks (>= 64 x 4 x 110 for IQ3_S) */
#define RQX_SORD 0x73516240u      /* s order 0, 4, 2, 6, 1, 5, 3, 7 (nibble i) */
#define RQX_GORD 0x3120u          /* g order 0, 2, 1, 3 (nibble i) */
typedef struct {
  u8 w[RQX_WB] __attribute__((aligned(16)));
  u8 x[2][RQX_T * RQX_XS] __attribute__((aligned(16)));
  float sx[2][8u * RQX_T] __attribute__((aligned(32)));
  u32 lut[1024] __attribute__((aligned(16)));
} rqx_lds_t; /* 65,536 B */
_Static_assert(sizeof(rqx_lds_t) == 65536u, "rqx_lds_t must be exactly the 64 KiB LDS of a workgroup");
_Static_assert(RQX_WB >= 64u * 4u * 110u, "IQ3_S weight rows (4 super-blocks of 110 B) must fit the staging area");

/* v(sb, s) of IQ2_S for the 8 outputs of this lane: ie_rq_sub_iq2s_lds's arithmetic. lw_row: the lane's weight row in
 * LDS (4-byte aligned; super-block sb at 82 sb, so 2-byte aligned for odd sb), lx_tok: the lane's A-operand token row,
 * lsx: the scales of this lane's 8 D tokens (16 jt + 8 h). */
static inline __attribute__((always_inline)) f8 rqx_leaf_iq2s(const LDSP u8 *lw_row, const u32 sb, const u32 s, const float d,
                                                              const LDSP u8 *lx_tok, const LDSP float *lsx, const LDSP u32 *lut,
                                                              const u32 h) {
#pragma clang fp contract(off)
  const u32 A = 82u * sb;
  const u32 qh = lw_row[A + 66u + s], sc = lw_row[A + 74u + s];
  u32 qlo, sgn;
  if ((sb & 1u) == 0u) { /* A % 4 == 0: the 4 bytes at A + 2 + 4 s straddle two words */
    const LDSP u32 *pq = (const LDSP u32 *)(lw_row + A + 4u * s);
    const LDSP u32 *ps = (const LDSP u32 *)(lw_row + A + 32u + 4u * s);
    qlo = rq_align(pq[0], pq[1], 16u);
    sgn = rq_align(ps[0], ps[1], 16u);
  } else { /* A % 4 == 2: aligned */
    qlo = *(const LDSP u32 *)(lw_row + A + 2u + 4u * s);
    sgn = *(const LDSP u32 *)(lw_row + A + 34u + 4u * s);
  }
  const float s0 = d * (0.5f + (float)(sc & 15u)) * 0.25f;
  const float s1 = d * (0.5f + (float)(sc >> 4u)) * 0.25f;
  v2i wv[2];
#pragma unroll
  for (u32 q = 0; q < 2u; q++) { /* B operand: weights 8 h .. 8 h + 7 (q = 0) and 16 + 8 h .. (q = 1): 8-group g8 = 2 q + h */
    const u32 g8 = 2u * q + h;
    const u32 idx = ie_byte(qlo, g8) | ((qh << (8u - 2u * g8)) & 0x300u);
    const u32 sb8 = ie_byte(sgn, g8);
    const u32 cp = lut[idx];
    wv[q] = (v2i){(int)RQ_SGN_B(cp & 0x03030303u, sb8 & 15u), (int)RQ_SGN_B((cp >> 4u) & 0x03030303u, sb8 >> 4u)};
  }
  const LDSP u8 *pa = lx_tok + 32u * sb + 8u * h;
  const v2i a0 = *(const LDSP v2i *)pa, a1 = *(const LDSP v2i *)(pa + 16u);
  const v8i z = {0, 0, 0, 0, 0, 0, 0, 0};
  const v8i c0 = IE_WMMA_IU8(1, a0, 1, wv[0], z, 0); /* == id0 (weights 0..15) */
  const v8i c1 = IE_WMMA_IU8(1, a1, 1, wv[1], z, 0); /* == id1 (weights 16..31) */
  const f8 dx = *(const LDSP f8 *)(lsx + 32u * sb);
  const f8 p0 = s0 * __builtin_convertvector(c0, f8); /* operand order as the raw dw0 * (float)id0 */
  const f8 p1 = s1 * __builtin_convertvector(c1, f8);
  return dx * (p0 + p1);
}

/* v(sb, s) of IQ3_S: ie_rq_sub_iq3s_lds's arithmetic (one scale per 32 weights). */
static inline __attribute__((always_inline)) f8 rqx_leaf_iq3s(const LDSP u8 *lw_row, const u32 sb, const u32 s, const float d,
                                                              const LDSP u8 *lx_tok, const LDSP float *lsx, const LDSP u32 *lut,
                                                              const u32 h) {
#pragma clang fp contract(off)
  const u32 A = 110u * sb;
  const u32 qh = lw_row[A + 66u + s];
  const u32 sc = ((u32)lw_row[A + 106u + (s >> 1u)] >> (4u * (s & 1u))) & 15u;
  const float dw = d * (float)(int)(1u + 2u * sc);
  v2i wv[2];
#pragma unroll
  for (u32 q = 0; q < 2u; q++) {
    const u32 g8 = 2u * q + h;
    const u32 w16 = *(const LDSP u16 *)(lw_row + A + 2u + 8u * s + 2u * g8);
    const u32 sb8 = lw_row[A + 74u + 4u * s + g8];
    const u32 i1 = (w16 & 255u) | (((qh >> (2u * g8)) & 1u) << 8u);
    const u32 i2 = (w16 >> 8u) | (((qh >> (2u * g8 + 1u)) & 1u) << 8u);
    wv[q] = (v2i){(int)ie_rq_ssign(lut[i1], ie_rq_mask4(sb8 & 15u)), (int)ie_rq_ssign(lut[i2], ie_rq_mask4(sb8 >> 4u))};
  }
  const LDSP u8 *pa = lx_tok + 32u * sb + 8u * h;
  const v2i a0 = *(const LDSP v2i *)pa, a1 = *(const LDSP v2i *)(pa + 16u);
  const v8i z = {0, 0, 0, 0, 0, 0, 0, 0};
  v8i c = IE_WMMA_IU8(1, a0, 1, wv[0], z, 0);
  c = IE_WMMA_IU8(1, a1, 1, wv[1], c, 0); /* == idot (exact int32) */
  const f8 dx = *(const LDSP f8 *)(lsx + 32u * sb);
  return dx * (dw * __builtin_convertvector(c, f8));
}

/* S(s) = (a0 + a2) + (a1 + a3), a_g = ((0.0f + v(g, s)) + v(g + 4, s)) + ...  (MB compile-time: sb parity is static) */
static inline __attribute__((always_inline)) f8 rqx_sum_s(const u32 type, const u32 MB, const LDSP u8 *lw_row, const u32 s,
                                                          const float *dsb, const LDSP u8 *lx_tok, const LDSP float *lsx,
                                                          const LDSP u32 *lut, const u32 h) {
#pragma clang fp contract(off)
  f8 A0 = (f8)(0.0f), A1 = (f8)(0.0f);
#pragma unroll
  for (u32 gi = 0; gi < 4u; gi++) {
    const u32 g = (RQX_GORD >> (4u * gi)) & 3u;
    f8 a = (f8)(0.0f);
#pragma unroll
    for (u32 sb = g; sb < MB; sb += 4u) {
      const f8 v = type == IE_RQ_IQ2_S ? rqx_leaf_iq2s(lw_row, sb, s, dsb[sb], lx_tok, lsx, lut, h)
                                       : rqx_leaf_iq3s(lw_row, sb, s, dsb[sb], lx_tok, lsx, lut, h);
      a = a + v;
    }
    if (gi == 0u) A0 = a;
    else if (gi == 1u) A0 = A0 + a;
    else if (gi == 2u) A1 = a;
    else A1 = A1 + a;
  }
  return A0 + A1;
}

static inline __attribute__((always_inline)) void rqx_body(const u32 type, const u32 MB, LDSP rqx_lds_t *L, const G u8 *ebase,
                                                           const G u8 *X, G float *Y, const u32 rows, const u32 nb,
                                                           const G u32 *list, const u32 p0, const u32 p1, const u32 xs,
                                                           const u32 ys, const u32 xdiv, const G float *res, const u32 rs,
                                                           const u32 rbase) {
#pragma clang fp contract(off)
  const u32 bs = type == IE_RQ_IQ2_S ? 82u : 110u, rowb = MB * bs; /* rowb % 4 == 0 (MB even) */
  const u32 t0 = tid(), l = lane(), h = l >> 4u;
  const u32 w = (u32)__builtin_amdgcn_readfirstlane(t0 >> 5u), rg = w & 3u, jt = w >> 2u;
  const u32 r_loc = 16u * rg + (l & 15u);
  const LDSP u8 *lw_row = L->w + r_loc * rowb;
  const u32 tk = t0 >> 3u, sbl = t0 & 7u; /* activation staging: token tk, super-block sbl of each s-slice */
  const int ldx = sbl < MB;
  rq_stage_lut_raw(type, (LDSP ie_rq_u64 *)0, L->lut, 0);

#pragma unroll 1
  for (u32 half = 0; half < 128u / RQX_R; half++) {
    const u32 hbase = rbase + RQX_R * half;
    if (hbase >= rows) break; /* uniform */
    if (half != 0u) barrier(); /* every wave has finished reading L->w of the previous pass */
    {                          /* stage rows hbase .. hbase + nr - 1 (contiguous nbytes) into L->w */
      const u32 nr = rows - hbase < RQX_R ? rows - hbase : RQX_R, nbytes = nr * rowb;
      const G u8 *src = ebase + (unsigned long)hbase * rowb;
      u32x4 wr[11];
#pragma unroll
      for (u32 i = 0; i < 11u; i++) { /* 11 x 16 x 256 = 45,056 >= RQX_WB; the address is clamped to 0 when invalid */
        const u32 o = 16u * (t0 + NT * i);
        wr[i] = *(const G u32x4 *)(src + (o + 16u <= nbytes ? o : 0u));
      }
#pragma unroll
      for (u32 i = 0; i < 11u; i++) {
        const u32 o = 16u * (t0 + NT * i);
        if (o + 16u <= nbytes) *(LDSP u32x4 *)(L->w + o) = wr[i];
      }
      const u32 ot = nbytes & ~15u; /* tail of 4 / 8 / 12 bytes */
      if (t0 < ((nbytes & 15u) >> 2u)) *(LDSP u32 *)(L->w + ot + 4u * t0) = *(const G u32 *)(src + ot + 4u * t0);
    }
    const u32 row = hbase + r_loc;

#pragma unroll 1
    for (u32 pb = p0; pb < p1; pb += RQX_T) {
      const u32 nj = p1 - pb < RQX_T ? p1 - pb : RQX_T;
      const u32 pj = pb + (tk < nj ? tk : 0u); /* partial tile: the extra tokens reread pair 0 of the tile */
      const u32 pid_ld = list ? list[pj] : pj;
      const G u8 *xrow = X + (unsigned long)(pid_ld / xdiv) * xs;
      const G float *xsc = (const G float *)(xrow + 32ul * nb);
      u32x4 rx0 = (u32x4)(0u), rx1 = (u32x4)(0u);
      float rsx = 0.0f;
      if (ldx) {
        const G u32x4 *xp = (const G u32x4 *)(xrow + 32u * (8u * sbl));
        rx0 = xp[0], rx1 = xp[1], rsx = xsc[8u * sbl];
        *(LDSP u32x4 *)(L->x[0] + tk * RQX_XS + 32u * sbl) = rx0;
        *(LDSP u32x4 *)(L->x[0] + tk * RQX_XS + 32u * sbl + 16u) = rx1;
        L->sx[0][32u * sbl + tk] = rsx;
      }
      barrier(); /* L->w, L->lut and slice 0 are complete; slice buffer 0 was last read before the previous barrier */

      float dsb[8];
#pragma unroll
      for (u32 sb = 0; sb < 8u; sb++) dsb[sb] = sb < MB ? ie_rq_h2f(*(const LDSP u16 *)(lw_row + bs * sb)) : 0.0f;
      const int jv = 16u * jt < nj; /* wave-uniform: this wave's 16-pair tile has a valid pair */
      const LDSP u8 *lx_tok0 = L->x[0] + (16u * jt + (l & 15u)) * RQX_XS;
      const LDSP float *lsx0 = L->sx[0] + 16u * jt + 8u * h;
      f8 T0 = (f8)(0.0f), T1 = (f8)(0.0f), U0 = (f8)(0.0f), F = (f8)(0.0f);
#pragma unroll 1
      for (u32 i = 0; i < 8u; i++) {
        const u32 s = (RQX_SORD >> (4u * i)) & 7u, bf = i & 1u;
        const int more = i + 1u < 8u;
        if (more && ldx) { /* prefetch slice i + 1 into registers */
          const u32 sn = (RQX_SORD >> (4u * (i + 1u))) & 7u;
          const G u32x4 *xp = (const G u32x4 *)(xrow + 32u * (8u * sbl + sn));
          rx0 = xp[0], rx1 = xp[1], rsx = xsc[8u * sbl + sn];
        }
        if (jv) {
          const f8 S = rqx_sum_s(type, MB, lw_row, s, dsb, lx_tok0 + bf * (RQX_T * RQX_XS), lsx0 + bf * (8u * RQX_T), L->lut, h);
          if ((i & 1u) == 0u) {
            if ((i & 2u) == 0u) T0 = S;
            else T1 = S;
          } else if ((i & 2u) == 0u) {
            T0 = T0 + S; /* S0 + S4  |  S1 + S5 */
          } else {
            T1 = T1 + S; /* S2 + S6  |  S3 + S7 */
            const f8 U = T0 + T1;
            if (i == 3u) U0 = U;
            else F = U0 + U;
          }
        }
        if (more) {
          if (ldx) {
            const u32 nbf = bf ^ 1u;
            *(LDSP u32x4 *)(L->x[nbf] + tk * RQX_XS + 32u * sbl) = rx0;
            *(LDSP u32x4 *)(L->x[nbf] + tk * RQX_XS + 32u * sbl + 16u) = rx1;
            L->sx[nbf][32u * sbl + tk] = rsx;
          }
          lbarrier();
        }
      }

      if (jv && row < rows) {
#pragma unroll
        for (u32 v = 0; v < 8u; v++) {
          const u32 slot = 16u * jt + 8u * h + v;
          if (slot < nj) {
            const u32 pid = list ? list[pb + slot] : pb + slot;
            G float *yp = (G float *)((G u8 *)Y + (unsigned long)pid * ys);
            const G float *rp = res ? (const G float *)((const G u8 *)res + (unsigned long)pid * rs) : 0;
            const float val = F[v];
            yp[row] = rp ? rp[row] + val : val;
          }
        }
      }
    }
  }
}

KERNEL ie_gemm_rq_exp_iq2s(const G u8 *qw, const G u8 *X, G float *Y, u32 rows, u32 nb, const G u32 *list,
                             const G u32 *offs, u32 np, u32 q_bytes, u32 xs, u32 ys, u32 xdiv,
                             const G float *res, u32 rs) {
  static LDS rqx_lds_t lds;
  if (rows == 0u || (nb != 32u && nb != 64u) || xdiv == 0u || !qw || !X || !Y) return;
  if ((((unsigned long)qw) & 15ul) != 0ul || (q_bytes & 15u) != 0u) return;
  const u32 e = tokid(), p0 = list ? offs[e] : 0u, p1 = list ? offs[e + 1u] : np, rbase = wgid() * 128u;
  if (p0 >= p1 || rbase >= rows) return; /* uniform, before any barrier */
  const G u8 *ebase = qw + (unsigned long)e * q_bytes;
  if (nb == 64u) rqx_body(IE_RQ_IQ2_S, 8u, &lds, ebase, X, Y, rows, nb, list, p0, p1, xs, ys, xdiv, res, rs, rbase);
  else rqx_body(IE_RQ_IQ2_S, 4u, &lds, ebase, X, Y, rows, nb, list, p0, p1, xs, ys, xdiv, res, rs, rbase);
}

KERNEL ie_gemm_rq_exp_iq3s(const G u8 *qw, const G u8 *X, G float *Y, u32 rows, u32 nb, const G u32 *list,
                             const G u32 *offs, u32 np, u32 q_bytes, u32 xs, u32 ys, u32 xdiv,
                             const G float *res, u32 rs) {
  static LDS rqx_lds_t lds;
  if (rows == 0u || (nb != 16u && nb != 32u) || xdiv == 0u || !qw || !X || !Y) return;
  if ((((unsigned long)qw) & 15ul) != 0ul || (q_bytes & 15u) != 0u) return;
  const u32 e = tokid(), p0 = list ? offs[e] : 0u, p1 = list ? offs[e + 1u] : np, rbase = wgid() * 128u;
  if (p0 >= p1 || rbase >= rows) return; /* uniform, before any barrier */
  const G u8 *ebase = qw + (unsigned long)e * q_bytes;
  if (nb == 16u) rqx_body(IE_RQ_IQ3_S, 2u, &lds, ebase, X, Y, rows, nb, list, p0, p1, xs, ys, xdiv, res, rs, rbase);
  else rqx_body(IE_RQ_IQ3_S, 4u, &lds, ebase, X, Y, rows, nb, list, p0, p1, xs, ys, xdiv, res, rs, rbase);
}
