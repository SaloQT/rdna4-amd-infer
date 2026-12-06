/* ie_gemm_x8.inc -- prompt-chunk GEMMs of MAT_Q8 weights (Q8_0) on gfx11 with the native 16x16x16 int8 WMMA (no
 * gfx12 layout swaps). One body (x8_gemm: X8_WR weight rows from rb, the pairs p0 .. p1 - 1) and two entries:
 *
 * ie_gemm_x8: by groups like ie_gexp_t, with its signature: group e = grid y (the pairs list[offs[e] .. offs[e + 1]),
 * or 0 .. np - 1 without a list; with a list, np > 1 splits each group's passes over np workgroups, grid y = groups
 * np), workgroup (grid x) = X8_WR rows. Pair p reads the Q8 row X + (p / xdiv) xs (40 nb
 * bytes: quants, then nb f32 scales) and writes the floats Y + p ys, plus the row res + p rs when res. kind
 * IE_KIND_Q8T: the weights in the tiled layout (ie_q8t_blk, src/hip.c q8_tile_experts), else row-major.
 *
 * ie_gemm_q8w: one matrix, the signature of ie_gemm_q8r (y = W x + bias + res for T tokens; xs: bytes between Q8
 * rows, ys and rs: floats between rows), grid x = windows of X8_TP X8_NP tokens, grid y = X8_WR rows. The windows of
 * one row tile are neighbours in dispatch order, so the workgroups reading the same weights run together and the
 * repeats come from the L2.
 *
 * The pairs (tokens) are the M side of each WMMA and the weight rows the N side: lane l holds weight row l & 15 of
 * the tile (its scale is one value per block) and in element e the pair 2e + (l >> 4) (gfx11 C layout), whose scales
 * come from LDS. A pass takes X8_TP pairs; their quants go through two LDS buffers X8_KB blocks at a time (the next
 * stage's loads in flight during this stage's math), and each wave's weights stream from memory once per pass,
 * X8_PF blocks ahead of the math. Per (row, pair) the sum runs over the blocks in order, each block adding
 * (dw da) isum exactly as decode computes that term: the values differ from ie_gexp_t (decode's lane tree) only in
 * the order of the float sums, and are bitwise those of ie_gemm_q8r. nb % X8_KB == 0 (src/hip.c checks).
 *
 * Included a second time with X8_SFX defined (kernels/ie_kernels.c): only ie_gemm_q8w, its names suffixed 64 (X8N), for
 * that include's X8_TT. */
#if defined(__GFX11__)
#ifdef X8_SFX
#define X8N(n) n##64
#else
#define X8N(n) n
typedef int x8_v4i __attribute__((ext_vector_type(4)));
#endif
#ifndef X8_RT
#define X8_RT 1u /* weight-row tiles (16 rows each) per wave */
#endif
#ifndef X8_TT
#define X8_TT 2u /* pair tiles (16 pairs each) per pass */
#endif
#ifndef X8_PF
#define X8_PF 3u /* blocks of weights in flight ahead of the math: 1, 3 or 7 (X8_PF + 1 divides X8_KB) */
#endif
#ifndef X8_NP
#define X8_NP 1u /* ie_gemm_q8w: passes per workgroup (src/hip.c: IE_Q8W_TOK) */
#endif
#ifndef X8_DIAG
#define X8_DIAG 0 /* experiments only (wrong output): 1 the loads without the math, 2 the math without weight loads */
#endif
#undef X8_KB
#undef X8_WR
#undef X8_TP
#undef X8_QS
#undef X8_NQ
#undef X8_ND
#define X8_KB 8u                  /* Q8 blocks per LDS stage */
#define X8_WR (8u * 16u * X8_RT)  /* rows per workgroup (src/hip.c: IE_X8_WR) */
#define X8_TP (16u * X8_TT)       /* pairs per pass */
#define X8_QS (X8_KB * 32u + 16u) /* LDS bytes per pair: padded so the 16 rows of a tile fall in different banks */
#define X8_NQ (X8_TP * X8_KB * 2u / NT) /* 16-byte quant pieces per thread and stage */
#define X8_ND ((X8_TP * X8_KB + NT - 1u) / NT) /* activation scales per thread and stage */
static LDS u8 X8N(x8_q)[2][X8_TP * X8_QS] __attribute__((aligned(16)));
static LDS float X8N(x8_d)[2][X8_KB * X8_TP] __attribute__((aligned(16))); /* [block][tile][half][e]: pair 16 j + 2 e + h */
#ifndef X8_SFX
static LDS float x8_y[X8_TP][8u * 16u]; /* ie_hc_upmix_t: the workgroup's results, [pair][16 wave + row] */
#endif
static inline __attribute__((always_inline)) void X8N(x8_gemm)(const G u8 *qw, const G f16 *qs, const G u8 *X, G u8 *Y,
                                                          u32 rows, u32 nb, const G u32 *list, u32 p0, u32 p1, u32 ps, u32 rb,
                                                          u32 xs, u32 ys, u32 xdiv, const G float *bias, const G u8 *res,
                                                          u32 rs, u32 tiled, u32 sstr) {
  /* sstr > 0 (ie_hc_upmix_t, X8_RT = 1): wave w takes rows (w / 2) sstr + rb + 16 (w % 2) .., and the results go to
   * x8_y instead of Y */
  const u32 t0 = tid(), w = t0 >> 5, l = lane(), h = l >> 4, c = l & 15u;
  const u32 rw = sstr ? (w >> 1) * sstr + rb + (w & 1u) * 16u : rb + w * 16u * X8_RT; /* the wave's first row */
  /* a row's blocks: 32 bytes and one scale apart, or in the tiled layout (ie_q8t_blk) 16 times that */
  const u32 wst = tiled ? 512u : 32u, sst = tiled ? 16u : 1u;
  const G u8 *wrow[X8_RT];
  const G f16 *srow[X8_RT];
#pragma unroll
  for (u32 i = 0; i < X8_RT; i++) {
    const u32 r = rw + 16u * i + c, rr = r < rows ? r : rows - 1u; /* rows past the end: computed, not stored */
    const unsigned long bi = tiled ? (unsigned long)(rr >> 4) * nb * 16u + (rr & 15u) : (unsigned long)rr * nb;
    wrow[i] = qw + bi * 32u;
    srow[i] = qs + bi;
  }
  /* the C operand of each block's first WMMA: an opaque zero kept in registers, so the WMMA takes the three-address
   * form instead of eight moves zeroing its accumulator per block and tile */
  v8i x8z = (v8i)(0);
  __asm__ volatile("" : "+v"(x8z));
  for (u32 pb = p0; pb < p1; pb += X8_TP * ps) { /* every ps-th pass from p0 */
    const u32 npp = p1 - pb < X8_TP ? p1 - pb : X8_TP;
    /* this thread's pieces of every stage: X8_NQ quant pieces and one scale, their source rows fixed for the pass */
    const G u8 *xq[X8_NQ];
    u32 lq[X8_NQ], vq[X8_NQ];
#pragma unroll
    for (u32 s = 0; s < X8_NQ; s++) {
      const u32 i = t0 + NT * s, pj = i >> 4, o = i & 15u;
      vq[s] = pj < npp;
      const u32 pid = list ? list[pb + (vq[s] ? pj : 0u)] : pb + pj;
      xq[s] = X + (unsigned long)(pid / xdiv) * xs + o * 16u;
      lq[s] = pj * X8_QS + o * 16u;
    }
    /* and X8_ND scales (block dk of pair dj): the stage's X8_KB X8_TP scales over the NT threads */
    const G float *xd[X8_ND];
    u32 ld[X8_ND], vd[X8_ND];
#pragma unroll
    for (u32 s = 0; s < X8_ND; s++) {
      const u32 i = t0 + NT * s, dk = i / X8_TP, dj = i % X8_TP, dm = dj & 15u;
      vd[s] = i < X8_TP * X8_KB && dj < npp;
      ld[s] = i < X8_TP * X8_KB ? dk * X8_TP + (dj & ~15u) + (dm & 1u) * 8u + (dm >> 1) : ~0u;
      const u32 pid = list ? list[pb + (vd[s] ? dj : 0u)] : pb + dj;
      xd[s] = (const G float *)(X + (unsigned long)(pid / xdiv) * xs + 32u * nb) + dk;
    }
    u32x4 rq[X8_NQ];
    float rd[X8_ND];
#define X8_FETCH(kb0_)                                                                       \
  do {                                                                                       \
    _Pragma("unroll") for (u32 s = 0; s < X8_NQ; s++) rq[s] = vq[s] ? *(const G u32x4 *)(xq[s] + ((kb0_) << 5)) : (u32x4)(0u); \
    _Pragma("unroll") for (u32 s = 0; s < X8_ND; s++) rd[s] = vd[s] ? xd[s][(kb0_)] : 0.0f;                         \
  } while (0)
#define X8_STORE(bf_)                                                                        \
  do {                                                                                       \
    _Pragma("unroll") for (u32 s = 0; s < X8_NQ; s++) *(LDSP u32x4 *)(X8N(x8_q)[bf_] + lq[s]) = rq[s]; \
    _Pragma("unroll") for (u32 s = 0; s < X8_ND; s++) if (ld[s] != ~0u) X8N(x8_d)[bf_][ld[s]] = rd[s];                   \
  } while (0)
    f8 acc[X8_RT][X8_TT];
#pragma unroll
    for (u32 i = 0; i < X8_RT; i++)
#pragma unroll
      for (u32 j = 0; j < X8_TT; j++) acc[i][j] = (f8)(0.0f);
    X8_FETCH(0u);
    X8_STORE(0u);
    lbarrier();
    /* the weights of block g in ring slot g % (X8_PF + 1), loaded X8_PF blocks ahead of their math */
    x8_v4i w0[X8_PF + 1u][X8_RT], w1[X8_PF + 1u][X8_RT];
    float wd[X8_PF + 1u][X8_RT];
#pragma unroll
    for (u32 q = 0; q < X8_PF; q++)
#pragma unroll
      for (u32 i = 0; i < X8_RT; i++) {
        const u32 g = q < nb ? q : nb - 1u;
        const G u32x4 *p = (const G u32x4 *)(wrow[i] + g * wst);
        w0[q][i] = __builtin_bit_cast(x8_v4i, p[0]), w1[q][i] = __builtin_bit_cast(x8_v4i, p[1]);
        wd[q][i] = (float)srow[i][g * sst];
      }
    u32 bf = 0;
    for (u32 kb0 = 0; kb0 < nb; kb0 += X8_KB) {
      const int more = kb0 + X8_KB < nb;
      if (more) X8_FETCH(kb0 + X8_KB); /* in flight during the math below */
      if (rw < rows) /* a wave whose rows all lie past the end only stages activations */
#pragma unroll
      for (u32 k = 0; k < X8_KB; k++) {
        const u32 sc = k % (X8_PF + 1u), sn = (k + X8_PF) % (X8_PF + 1u); /* ring slots: X8_PF + 1 divides X8_KB */
        const u32 gn = kb0 + k + X8_PF < nb ? kb0 + k + X8_PF : nb - 1u;
#pragma unroll
        for (u32 i = 0; i < X8_RT; i++) {
#if X8_DIAG == 2 /* experiment (wrong output): the math without the weight loads */
          w0[sn][i] = (x8_v4i)((int)gn), w1[sn][i] = (x8_v4i)((int)gn + 1), wd[sn][i] = 1.0f;
#else
          const G u32x4 *p = (const G u32x4 *)(wrow[i] + gn * wst);
          w0[sn][i] = __builtin_bit_cast(x8_v4i, p[0]), w1[sn][i] = __builtin_bit_cast(x8_v4i, p[1]);
          wd[sn][i] = (float)srow[i][gn * sst];
#endif
        }
#pragma unroll
        for (u32 j = 0; j < X8_TT; j++) {
          if (16u * j >= npp) break; /* no pairs in this tile (the whole wave) */
          const LDSP u8 *ap = X8N(x8_q)[bf] + (16u * j + c) * X8_QS + (k << 5);
          const x8_v4i a0 = *(const LDSP x8_v4i *)ap, a1 = *(const LDSP x8_v4i *)(ap + 16u);
          const LDSP f32x4 *dp = (const LDSP f32x4 *)(X8N(x8_d)[bf] + k * X8_TP + 16u * j + 8u * h);
          const f32x4 d0 = dp[0], d1 = dp[1];
          const float dx[8] = {d0.x, d0.y, d0.z, d0.w, d1.x, d1.y, d1.z, d1.w};
#pragma unroll
          for (u32 i = 0; i < X8_RT; i++) {
#if X8_DIAG == 1 /* experiment (wrong output): the loads without the math */
            acc[i][j][0] += (float)(w0[sc][i].x ^ w1[sc][i].y ^ a0.x ^ a1.y) * (wd[sc][i] * dx[0]);
#else
            v8i cc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0, true, w0[sc][i], x8z, false);
            cc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1, true, w1[sc][i], cc, false);
#pragma unroll
            for (u32 v = 0; v < 8u; v++) acc[i][j][v] += (wd[sc][i] * dx[v]) * (float)cc[v];
#endif
          }
        }
      }
      if (more) X8_STORE(bf ^ 1u); /* nobody reads that buffer in this stage */
      lbarrier();
      bf ^= 1u;
    }
#undef X8_FETCH
#undef X8_STORE
#pragma unroll
    for (u32 j = 0; j < X8_TT; j++)
#pragma unroll
      for (u32 v = 0; v < 8u; v++) {
        const u32 pj = 16u * j + 2u * v + h;
        if (pj >= npp) continue;
        const u32 pid = list ? list[pb + pj] : pb + pj;
#ifndef X8_SFX
        if (sstr) {
          x8_y[pj][16u * w + c] = epilogue(acc[0][j][v], rw + c, bias, 0);
          continue;
        }
#endif
        G float *yr = (G float *)(Y + (unsigned long)pid * ys);
        const G float *rr = res ? (const G float *)(res + (unsigned long)pid * rs) : 0;
#pragma unroll
        for (u32 i = 0; i < X8_RT; i++) {
          const u32 r = rw + 16u * i + c;
          if (r < rows) yr[r] = epilogue(acc[i][j][v], r, bias, rr);
        }
      }
  }
}
#ifndef X8_SFX
KERNEL ie_gemm_x8(const G u32 *qw0, const G u16 *qs0, const G u8 *X, G u8 *Y, u32 rows, u32 nb, const G u32 *list,
                  const G u32 *offs, u32 np, u32 qwn, u32 qsn, u32 xs, u32 ys, u32 xdiv, u32 kind, const G u8 *res, u32 rs) {
  /* with a list, np (0: 1) workgroups share each expert's row tile, workgroup q taking the passes q, q + np, ..:
   * they run side by side (grid y = expert np + q), so a busy expert's tile is read once from memory for several
   * passes and the L2 serves the rest */
  const u32 ns = list && np ? np : 1u, e = list ? tokid() / ns : 0u, q = list ? tokid() % ns : 0u;
  const u32 p0 = (list ? offs[e] : 0u) + q * X8_TP, p1 = list ? offs[e + 1u] : np;
  if (p0 >= p1 || wgid() * X8_WR >= rows) return; /* the whole workgroup */
  x8_gemm((const G u8 *)(qw0 + (unsigned long)e * qwn), (const G f16 *)(qs0 + (unsigned long)e * qsn), X, Y, rows, nb,
          list, p0, p1, ns, wgid() * X8_WR, xs, ys, xdiv, 0, res, rs, kind == IE_KIND_Q8T, 0u);
}
#endif
KERNEL X8N(ie_gemm_q8w)(const G u32 *qw, const G f16 *qs, const G u8 *xq, G float *y, u32 rows, u32 nb, const G float *bias,
                   const G float *res, u32 T, u32 xs, u32 ys, u32 rs) {
  const u32 p0 = wgid() * (X8_TP * X8_NP), rb = tokid() * X8_WR;
  if (p0 >= T || rb >= rows) return; /* the whole workgroup */
  const u32 p1 = T - p0 < X8_TP * X8_NP ? T : p0 + X8_TP * X8_NP;
  X8N(x8_gemm)((const G u8 *)qw, qs, xq, (G u8 *)y, rows, nb, 0, p0, p1, 1u, rb, xs, 4u * ys, 1u, bias, (const G u8 *)res,
               4u * rs, 0u, 0u);
}
#if X8_RT == 1 && !defined(X8_SFX)
/* Qwen4's HC block after the w_down GEMM, for a prompt chunk: the w_up GEMM (rows s n + d of the 4 streams, K = 256,
 * Q8 input xq: ie_hc_silu's) and ie_hc_mix in one launch, so the GEMM's 4 n floats per token never go to memory.
 * Grid x = n / 32 blocks of dims d0 .., grid y = windows of X8_TP tokens. Wave w computes stream w / 2's rows
 * d0 + 16 (w % 2) .. + 15 for the window as ie_gemm_q8w does, into x8_y; then wave w mixes the tokens w, w + 8, ..
 * (lane: dim d0 + lane) and quantizes their 32 dims (one Q8 block) as ie_hc_mix does, so the results are bitwise
 * those of ie_gemm_q8w + ie_hc_mix. */
KERNEL ie_hc_upmix_t(const G u32 *qw, const G f16 *qs, const G u8 *xq, u32 xs, const G float *xn, u32 as, G float *out,
                     u32 bs, G u8 *qo, u32 qstr, u32 n, float escale, u32 T) {
  const u32 d0 = wgid() * 32u, p0 = tokid() * X8_TP; /* grid x: the dim blocks of a window side by side */
  if (p0 >= T) return; /* the whole workgroup */
  const u32 p1 = T - p0 < X8_TP ? T : p0 + X8_TP, np = p1 - p0, w = tid() >> 5, l = lane();
  float av[X8_TP / 8u][4]; /* the mix's xn values, loaded before the GEMM so their latency hides behind it */
#pragma unroll
  for (u32 i = 0; i < X8_TP / 8u; i++) {
    const u32 pj = w + 8u * i;
    const G float *a = (const G float *)((const G u8 *)xn + (unsigned long)(p0 + (pj < np ? pj : 0u)) * as) + d0 + l;
#pragma unroll
    for (u32 s = 0; s < 4u; s++) av[i][s] = a[s * n];
  }
  x8_gemm((const G u8 *)qw, qs, xq, 0, 4u * n, 8u, 0, p0, p1, 1u, d0, xs, 0u, 1u, 0, 0, 0u, 0u, n);
  lbarrier();
#pragma unroll
  for (u32 i = 0; i < X8_TP / 8u; i++) {
    const u32 pj = w + 8u * i, t = p0 + pj;
    if (pj >= np) break; /* the whole wave */
    float acc = 0.0f;
#pragma unroll
    for (u32 s = 0; s < 4u; s++) acc += av[i][s] * sigmoidf(x8_y[pj][32u * s + l]);
    const float y = acc * escale;
    ((G float *)((G u8 *)out + (unsigned long)t * bs))[d0 + l] = y;
    if (qo) quant_wave(y, (d0 + l) >> 5, qo + (unsigned long)t * qstr, n >> 5);
  }
}
#endif

#if defined(__GFX11__) && !defined(X8_SFX)
/* ie_gemm_q8w64_k4: small-T dense MAT_Q8 GEMM with 32 rows/WG (2 row tiles x 4 K-slice waves) and 64-token passes.
 * Waves kw=0..3 of each 16-row tile read blocks kb0+0..3 simultaneously (128 bytes contiguous per row = 1 cache line),
 * then reduce via LDS (reusing x8s_lds) with no second launch. Requires nb % 4 == 0. */
#define X8S_KB 4u
#define X8S_TT 4u
#define X8S_TP (16u * X8S_TT)       /* 64 tokens per pass */
#define X8S_QS (X8S_KB * 32u + 16u) /* 144 bytes per token */
#define X8S_WR 32u                  /* 2 x 16 rows per workgroup */
#define X8S_NQ (X8S_TP * X8S_KB * 2u / NT) /* 2 u32x4 pieces per thread */
static LDS union {
  struct {
    u8 q[2][X8S_TP * X8S_QS];
    float d[2][X8S_KB * X8S_TP];
  } s;
  float red[2][3][2][8][32]; /* [rw_idx][kw-1][j%2][v][lane] = 12288 B <= 20480 B */
} x8s_lds __attribute__((aligned(16)));

KERNEL ie_gemm_q8w64_k4(const G u32 *qw, const G f16 *qs, const G u8 *xq, G float *y, u32 rows, u32 nb,
                        const G float *bias, const G float *res, u32 T, u32 xs, u32 ys, u32 rs) {
  const u32 p0 = wgid() * X8S_TP, rb = tokid() * X8S_WR;
  if (p0 >= T || rb >= rows) return;
  const u32 npp = T - p0 < X8S_TP ? T - p0 : X8S_TP;
  const u32 t0 = tid(), w = t0 >> 5, l = lane(), h = l >> 4, c = l & 15u;
  const u32 rw_idx = w >> 2, kw = w & 3u;
  const u32 rw = rb + rw_idx * 16u;
  const u32 r = rw + c, rr = r < rows ? r : rows - 1u;
  const G u8 *wrow = (const G u8 *)qw + (unsigned long)rr * nb * 32u;
  const G f16 *srow = qs + (unsigned long)rr * nb;

  const G u8 *xp[X8S_NQ];
  u32 lq[X8S_NQ], vq[X8S_NQ];
#pragma unroll
  for (u32 s = 0; s < X8S_NQ; s++) {
    const u32 i = t0 + NT * s, pj = i >> 3, o = i & 7u;
    vq[s] = pj < npp;
    xp[s] = xq + (unsigned long)(p0 + (vq[s] ? pj : 0u)) * xs + o * 16u;
    lq[s] = pj * X8S_QS + o * 16u;
  }
  const u32 dk = t0 >> 6, dj = t0 & 63u, dm = dj & 15u;
  const u32 vd = dj < npp;
  const u32 ld = dk * X8S_TP + (dj & ~15u) + (dm & 1u) * 8u + (dm >> 1);
  const G float *xd = (const G float *)(xq + (unsigned long)(p0 + (vd ? dj : 0u)) * xs + 32u * nb) + dk;

  u32x4 rq[X8S_NQ];
  float rd;
#define X8S_FETCH(kb0_)                                                                        \
  do {                                                                                         \
    _Pragma("unroll") for (u32 s = 0; s < X8S_NQ; s++)                                         \
        rq[s] = vq[s] ? *(const G u32x4 *)(xp[s] + ((kb0_) << 5)) : (u32x4)(0u);               \
    rd = vd ? xd[(kb0_)] : 0.0f;                                                               \
  } while (0)
#define X8S_STORE(bf_)                                                                         \
  do {                                                                                         \
    _Pragma("unroll") for (u32 s = 0; s < X8S_NQ; s++)                                         \
        *(LDSP u32x4 *)(x8s_lds.s.q[bf_] + lq[s]) = rq[s];                                     \
    x8s_lds.s.d[bf_][ld] = rd;                                                                 \
  } while (0)

  v8i x8z = (v8i)(0);
  __asm__ volatile("" : "+v"(x8z));
  f8 acc[X8S_TT];
#pragma unroll
  for (u32 j = 0; j < X8S_TT; j++) acc[j] = (f8)(0.0f);

  X8S_FETCH(0u);
  X8S_STORE(0u);
  const G u32x4 *wp0 = (const G u32x4 *)(wrow + (kw << 5));
  x8_v4i w0c = __builtin_bit_cast(x8_v4i, wp0[0]);
  x8_v4i w1c = __builtin_bit_cast(x8_v4i, wp0[1]);
  float wdc = (float)srow[kw];
  lbarrier();

  u32 bf = 0u;
  for (u32 kb0 = 0u; kb0 < nb; kb0 += X8S_KB) {
    const int more = kb0 + X8S_KB < nb;
    x8_v4i w0n = w0c, w1n = w1c;
    float wdn = wdc;
    if (more) {
      X8S_FETCH(kb0 + X8S_KB);
      const u32 gn = kb0 + X8S_KB + kw;
      const G u32x4 *wp = (const G u32x4 *)(wrow + (gn << 5));
      w0n = __builtin_bit_cast(x8_v4i, wp[0]);
      w1n = __builtin_bit_cast(x8_v4i, wp[1]);
      wdn = (float)srow[gn];
    }
    if (rw < rows) {
#pragma unroll
      for (u32 j = 0; j < X8S_TT; j++) {
        if (16u * j >= npp) break;
        const LDSP u8 *ap = x8s_lds.s.q[bf] + (16u * j + c) * X8S_QS + (kw << 5);
        const x8_v4i a0 = *(const LDSP x8_v4i *)ap, a1 = *(const LDSP x8_v4i *)(ap + 16u);
        const LDSP f32x4 *dp = (const LDSP f32x4 *)(x8s_lds.s.d[bf] + kw * X8S_TP + 16u * j + 8u * h);
        const f32x4 d0 = dp[0], d1 = dp[1];
        const float dx[8] = {d0.x, d0.y, d0.z, d0.w, d1.x, d1.y, d1.z, d1.w};
        v8i cc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0, true, w0c, x8z, false);
        cc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1, true, w1c, cc, false);
#pragma unroll
        for (u32 v = 0; v < 8u; v++) acc[j][v] += (wdc * dx[v]) * (float)cc[v];
      }
    }
    if (more) {
      X8S_STORE(bf ^ 1u);
      w0c = w0n;
      w1c = w1n;
      wdc = wdn;
    }
    lbarrier();
    bf ^= 1u;
  }
#undef X8S_FETCH
#undef X8S_STORE

  /* Reduce across kw=0..3 in two 2-tile halves via x8s_lds.red (loop ended with lbarrier). */
  if (rw < rows) {
    if (kw > 0u) {
#pragma unroll
      for (u32 j = 0; j < 2u; j++)
#pragma unroll
        for (u32 v = 0; v < 8u; v++) x8s_lds.red[rw_idx][kw - 1u][j][v][l] = acc[j][v];
    }
  }
  lbarrier();
  if (rw < rows && kw == 0u && r < rows) {
#pragma unroll
    for (u32 j = 0; j < 2u; j++) {
      if (16u * j >= npp) break;
#pragma unroll
      for (u32 v = 0; v < 8u; v++) {
        const u32 pj = 16u * j + 2u * v + h;
        if (pj >= npp) continue;
        float s = acc[j][v];
        s += x8s_lds.red[rw_idx][0][j][v][l];
        s += x8s_lds.red[rw_idx][1][j][v][l];
        s += x8s_lds.red[rw_idx][2][j][v][l];
        const u32 pid = p0 + pj;
        const G float *rrp = res ? res + (unsigned long)pid * rs : 0;
        y[(unsigned long)pid * ys + r] = epilogue(s, r, bias, rrp);
      }
    }
  }
  if (npp > 32u) {
    lbarrier();
    if (rw < rows) {
      if (kw > 0u) {
#pragma unroll
        for (u32 j = 0; j < 2u; j++)
#pragma unroll
          for (u32 v = 0; v < 8u; v++) x8s_lds.red[rw_idx][kw - 1u][j][v][l] = acc[2u + j][v];
      }
    }
    lbarrier();
    if (rw < rows && kw == 0u && r < rows) {
#pragma unroll
      for (u32 j = 0; j < 2u; j++) {
        if (32u + 16u * j >= npp) break;
#pragma unroll
        for (u32 v = 0; v < 8u; v++) {
          const u32 pj = 32u + 16u * j + 2u * v + h;
          if (pj >= npp) continue;
          float s = acc[2u + j][v];
          s += x8s_lds.red[rw_idx][0][j][v][l];
          s += x8s_lds.red[rw_idx][1][j][v][l];
          s += x8s_lds.red[rw_idx][2][j][v][l];
          const u32 pid = p0 + pj;
          const G float *rrp = res ? res + (unsigned long)pid * rs : 0;
          y[(unsigned long)pid * ys + r] = epilogue(s, r, bias, rrp);
        }
      }
    }
  }
}
#endif

#if defined(__GFX11__) && !defined(X8_SFX) && !defined(X8_SFX2)
/* ie_hc_upmix_rn_t: dedicated single-stage (nb=8) 64-token w_up WMMA GEMM + HC mix with bitwise xn recompute.
 * Reuses LDS between {q, d} (19,456 B) and y[32][128] (16,384 B) in two 32-token halves -> 19,456 B total LDS. */
#define URN_KB 8u
#define URN_TT 4u
#define URN_TP (16u * URN_TT)       /* 64 tokens per WG */
#define URN_QS (URN_KB * 32u + 16u) /* 272 bytes per token */
#define URN_NQ (URN_TP * URN_KB * 2u / NT) /* 4 u32x4 pieces per thread */
#define URN_ND (URN_TP * URN_KB / NT)      /* 2 float scales per thread */
static LDS union {
  struct {
    u8 q[URN_TP * URN_QS];    /* 64 * 272 = 17408 B */
    float d[URN_KB * URN_TP]; /* 8 * 64 * 4 = 2048 B */
  } s;
  float y[32u][128u];         /* 32 * 128 * 4 = 16384 B */
} urn_lds __attribute__((aligned(16)));

KERNEL ie_hc_upmix_rn_t(const G u32 *qw, const G f16 *qs, const G u8 *xq, u32 xs, const G float *rn, u32 rns,
                        const G float *nw, const G float *rs_inv, u32 rsis, G float *out, u32 bs, G u8 *qo, u32 qstr,
                        u32 n, float escale, u32 T) {
  const u32 d0 = wgid() * 32u, p0 = tokid() * URN_TP;
  if (p0 >= T) return;
  const u32 np = T - p0 < URN_TP ? T - p0 : URN_TP;
  const u32 t0 = tid(), w = t0 >> 5, l = lane(), h = l >> 4, c = l & 15u;
  const u32 rw = (w >> 1) * n + d0 + (w & 1u) * 16u;
  const G u8 *wrow = (const G u8 *)qw + (unsigned long)(rw + c) * 8u * 32u;
  const G f16 *srow = qs + (unsigned long)(rw + c) * 8u;

  /* Stage the 64 tokens x 8 blocks of xq into single-buffered LDS */
#pragma unroll
  for (u32 s = 0; s < URN_NQ; s++) {
    const u32 i = t0 + NT * s, pj = i >> 4, o = i & 15u;
    const u32 v = pj < np;
    const u32x4 qv = v ? *(const G u32x4 *)(xq + (unsigned long)(p0 + pj) * xs + o * 16u) : (u32x4)(0u);
    *(LDSP u32x4 *)(urn_lds.s.q + pj * URN_QS + o * 16u) = qv;
  }
#pragma unroll
  for (u32 s = 0; s < URN_ND; s++) {
    const u32 i = t0 + NT * s, dk = i >> 6, dj = i & 63u, dm = dj & 15u;
    const u32 ld = dk * URN_TP + (dj & ~15u) + (dm & 1u) * 8u + (dm >> 1);
    const float dv = dj < np ? ((const G float *)(xq + (unsigned long)(p0 + dj) * xs + 256u))[dk] : 0.0f;
    urn_lds.s.d[ld] = dv;
  }
  /* Prefetch block 0 while LDS stores + barrier complete */
  const G u32x4 *wp0 = (const G u32x4 *)wrow;
  x8_v4i w0c = __builtin_bit_cast(x8_v4i, wp0[0]);
  x8_v4i w1c = __builtin_bit_cast(x8_v4i, wp0[1]);
  float wdc = (float)srow[0];
  v8i x8z = (v8i)(0);
  __asm__ volatile("" : "+v"(x8z));
  f8 acc[URN_TT];
#pragma unroll
  for (u32 j = 0; j < URN_TT; j++) acc[j] = (f8)(0.0f);
  lbarrier();

  /* Do not unroll k: keeps VGPRs low (0 spills on hal's ROCm LLVM) while prefetching block k+1 */
#pragma clang loop unroll(disable)
  for (u32 k = 0; k < URN_KB; k++) {
    x8_v4i w0n = w0c, w1n = w1c;
    float wdn = wdc;
    if (k + 1u < URN_KB) {
      const G u32x4 *p = (const G u32x4 *)(wrow + ((k + 1u) << 5));
      w0n = __builtin_bit_cast(x8_v4i, p[0]);
      w1n = __builtin_bit_cast(x8_v4i, p[1]);
      wdn = (float)srow[k + 1u];
    }
#pragma unroll
    for (u32 j = 0; j < URN_TT; j++) {
      if (16u * j >= np) break;
      const LDSP u8 *ap = urn_lds.s.q + (16u * j + c) * URN_QS + (k << 5);
      const x8_v4i a0 = *(const LDSP x8_v4i *)ap, a1 = *(const LDSP x8_v4i *)(ap + 16u);
      const LDSP f32x4 *dp = (const LDSP f32x4 *)(urn_lds.s.d + k * URN_TP + 16u * j + 8u * h);
      const f32x4 d0 = dp[0], d1 = dp[1];
      const float dx[8] = {d0.x, d0.y, d0.z, d0.w, d1.x, d1.y, d1.z, d1.w};
      v8i cc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0, true, w0c, x8z, false);
      cc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1, true, w1c, cc, false);
#pragma unroll
      for (u32 v = 0; v < 8u; v++) acc[j][v] += (wdc * dx[v]) * (float)cc[v];
      __asm__ volatile("" : "+v"(acc[j]));
    }
    w0c = w0n;
    w1c = w1n;
    wdc = wdn;
  }

  /* Load the 4 stream norm weights for this dim block (constant across all 64 tokens) */
  float nwv[4];
#pragma unroll
  for (u32 s = 0; s < 4u; s++) nwv[s] = nw[s * n + d0 + l];

  /* Two 32-token halves sharing urn_lds.y[32][128] */
  lbarrier();
#pragma unroll
  for (u32 j = 0; j < 2u; j++)
#pragma unroll
    for (u32 v = 0; v < 8u; v++) {
      const u32 pj = 16u * j + 2u * v + h;
      if (pj < np) urn_lds.y[pj][16u * w + c] = acc[j][v];
    }
  lbarrier();
#pragma unroll
  for (u32 i = 0; i < 4u; i++) {
    const u32 pj = w + 8u * i, t = p0 + pj;
    if (pj >= np) break;
    const G float *rnp = (const G float *)((const G u8 *)rn + (unsigned long)t * rns) + d0 + l;
    const G float *rip = (const G float *)((const G u8 *)rs_inv + (unsigned long)t * rsis);
    float sum = 0.0f;
#pragma unroll
    for (u32 s = 0; s < 4u; s++) {
      const float xn_v = rnp[s * n] * rip[s] * nwv[s];
      sum += xn_v * sigmoidf(urn_lds.y[pj][32u * s + l]);
    }
    const float yv = sum * escale;
    ((G float *)((G u8 *)out + (unsigned long)t * bs))[d0 + l] = yv;
    if (qo) quant_wave(yv, (d0 + l) >> 5, qo + (unsigned long)t * qstr, n >> 5);
  }

  if (np > 32u) {
    lbarrier();
#pragma unroll
    for (u32 j = 0; j < 2u; j++)
#pragma unroll
      for (u32 v = 0; v < 8u; v++) {
        const u32 pj = 32u + 16u * j + 2u * v + h;
        if (pj < np) urn_lds.y[pj - 32u][16u * w + c] = acc[2u + j][v];
      }
    lbarrier();
#pragma unroll
    for (u32 i = 0; i < 4u; i++) {
      const u32 pj = 32u + w + 8u * i, t = p0 + pj;
      if (pj >= np) break;
      const G float *rnp = (const G float *)((const G u8 *)rn + (unsigned long)t * rns) + d0 + l;
      const G float *rip = (const G float *)((const G u8 *)rs_inv + (unsigned long)t * rsis);
      float sum = 0.0f;
#pragma unroll
      for (u32 s = 0; s < 4u; s++) {
        const float xn_v = rnp[s * n] * rip[s] * nwv[s];
        sum += xn_v * sigmoidf(urn_lds.y[pj - 32u][32u * s + l]);
      }
      const float yv = sum * escale;
      ((G float *)((G u8 *)out + (unsigned long)t * bs))[d0 + l] = yv;
      if (qo) quant_wave(yv, (d0 + l) >> 5, qo + (unsigned long)t * qstr, n >> 5);
    }
  }
}
#endif

#if defined(__GFX11__) && !defined(X8_SFX) && !defined(X8_SFX2)
/* ie_gemm_x8_gul: fused gate/up MAT_Q8/Q8T expert WMMA GEMM + SwiGLU + Q8_0 quantization for prompt chunks.
 * Grid (eff / 64, n_exp * ns), block 256. Waves 0..3 compute gate rows rb + 16*w; waves 4..7 compute matching
 * up rows eff + rb + 16*(w-4). Unions LDS stage {q[2], d[2]} (19,456 B) with epilogue y[32][128] (16,384 B).
 * 100% bitwise identical to ie_gemm_x8 + ie_swiglu! */
static LDS union {
  struct {
    u8 q[2][X8_TP * X8_QS];
    float d[2][X8_KB * X8_TP];
  } s;
  float y[X8_TP][8u * 16u];
} x8g_lds __attribute__((aligned(16)));

KERNEL ie_gemm_x8_gul(const G u32 *qw0, const G u16 *qs0, const G u8 *X, G u8 *MQ, u32 eff, u32 nb,
                      const G u32 *list, const G u32 *offs, u32 ns_in, u32 qwn, u32 qsn, u32 xs, u32 qstr,
                      u32 xdiv, u32 kind) {
  const u32 ns = ns_in ? ns_in : 1u, e = tokid() / ns, q = tokid() % ns;
  const u32 p0 = offs[e] + q * X8_TP, p1 = offs[e + 1u];
  const u32 rb = wgid() * 64u;
  if (p0 >= p1 || rb >= eff) return;
  const u32 t0 = tid(), w = t0 >> 5, l = lane(), h = l >> 4, c = l & 15u;
  const u32 rw = (w >= 4u ? eff : 0u) + rb + (w & 3u) * 16u;
  const u32 tiled = kind == IE_KIND_Q8T;
  const u32 wst = tiled ? 512u : 32u, sst = tiled ? 16u : 1u;
  const G u8 *qw = (const G u8 *)(qw0 + (unsigned long)e * qwn);
  const G f16 *qs = (const G f16 *)(qs0 + (unsigned long)e * qsn);
  const u32 rr = rw + c;
  const unsigned long bi = tiled ? (unsigned long)(rr >> 4) * nb * 16u + (rr & 15u) : (unsigned long)rr * nb;
  const G u8 *wrow = qw + bi * 32u;
  const G f16 *srow = qs + bi;

  v8i x8z = (v8i)(0);
  __asm__ volatile("" : "+v"(x8z));

  for (u32 pb = p0; pb < p1; pb += X8_TP * ns) {
    if (pb > p0) lbarrier(); /* previous pass's x8g_lds.y reads done before x8g_lds.s writes */
    const u32 npp = p1 - pb < X8_TP ? p1 - pb : X8_TP;
    const G u8 *xq[X8_NQ];
    u32 lq[X8_NQ], vq[X8_NQ];
#pragma unroll
    for (u32 s = 0; s < X8_NQ; s++) {
      const u32 i = t0 + NT * s, pj = i >> 4, o = i & 15u;
      vq[s] = pj < npp;
      const u32 pid = list[pb + (vq[s] ? pj : 0u)];
      xq[s] = X + (unsigned long)(pid / xdiv) * xs + o * 16u;
      lq[s] = pj * X8_QS + o * 16u;
    }
    const G float *xd[X8_ND];
    u32 ld[X8_ND], vd[X8_ND];
#pragma unroll
    for (u32 s = 0; s < X8_ND; s++) {
      const u32 i = t0 + NT * s, dk = i / X8_TP, dj = i % X8_TP, dm = dj & 15u;
      vd[s] = i < X8_TP * X8_KB && dj < npp;
      ld[s] = i < X8_TP * X8_KB ? dk * X8_TP + (dj & ~15u) + (dm & 1u) * 8u + (dm >> 1) : ~0u;
      const u32 pid = list[pb + (vd[s] ? dj : 0u)];
      xd[s] = (const G float *)(X + (unsigned long)(pid / xdiv) * xs + 32u * nb) + dk;
    }
    u32x4 rq[X8_NQ];
    float rd[X8_ND];
#define X8G_FETCH(kb0_)                                                                        \
  do {                                                                                         \
    _Pragma("unroll") for (u32 s = 0; s < X8_NQ; s++)                                          \
        rq[s] = vq[s] ? *(const G u32x4 *)(xq[s] + ((kb0_) << 5)) : (u32x4)(0u);               \
    _Pragma("unroll") for (u32 s = 0; s < X8_ND; s++) rd[s] = vd[s] ? xd[s][(kb0_)] : 0.0f;    \
  } while (0)
#define X8G_STORE(bf_)                                                                         \
  do {                                                                                         \
    _Pragma("unroll") for (u32 s = 0; s < X8_NQ; s++)                                          \
        *(LDSP u32x4 *)(x8g_lds.s.q[bf_] + lq[s]) = rq[s];                                     \
    _Pragma("unroll") for (u32 s = 0; s < X8_ND; s++)                                          \
        if (ld[s] != ~0u) x8g_lds.s.d[bf_][ld[s]] = rd[s];                                     \
  } while (0)

    f8 acc[X8_TT];
#pragma unroll
    for (u32 j = 0; j < X8_TT; j++) acc[j] = (f8)(0.0f);
    X8G_FETCH(0u);
    X8G_STORE(0u);
    lbarrier();

    x8_v4i w0[X8_PF + 1u], w1[X8_PF + 1u];
    float wd[X8_PF + 1u];
#pragma unroll
    for (u32 qp = 0; qp < X8_PF; qp++) {
      const u32 g = qp < nb ? qp : nb - 1u;
      const G u32x4 *p = (const G u32x4 *)(wrow + g * wst);
      w0[qp] = __builtin_bit_cast(x8_v4i, p[0]);
      w1[qp] = __builtin_bit_cast(x8_v4i, p[1]);
      wd[qp] = (float)srow[g * sst];
    }
    u32 bf = 0u;
    for (u32 kb0 = 0u; kb0 < nb; kb0 += X8_KB) {
      const int more = kb0 + X8_KB < nb;
      if (more) X8G_FETCH(kb0 + X8_KB);
#pragma unroll
      for (u32 k = 0u; k < X8_KB; k++) {
        const u32 sc = k % (X8_PF + 1u), sn = (k + X8_PF) % (X8_PF + 1u);
        const u32 gn = kb0 + k + X8_PF < nb ? kb0 + k + X8_PF : nb - 1u;
        const G u32x4 *p = (const G u32x4 *)(wrow + gn * wst);
        w0[sn] = __builtin_bit_cast(x8_v4i, p[0]);
        w1[sn] = __builtin_bit_cast(x8_v4i, p[1]);
        wd[sn] = (float)srow[gn * sst];
#pragma unroll
        for (u32 j = 0u; j < X8_TT; j++) {
          if (16u * j >= npp) break;
          const LDSP u8 *ap = x8g_lds.s.q[bf] + (16u * j + c) * X8_QS + (k << 5);
          const x8_v4i a0 = *(const LDSP x8_v4i *)ap, a1 = *(const LDSP x8_v4i *)(ap + 16u);
          const LDSP f32x4 *dp = (const LDSP f32x4 *)(x8g_lds.s.d[bf] + k * X8_TP + 16u * j + 8u * h);
          const f32x4 d0 = dp[0], d1 = dp[1];
          const float dx[8] = {d0.x, d0.y, d0.z, d0.w, d1.x, d1.y, d1.z, d1.w};
          v8i cc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0, true, w0[sc], x8z, false);
          cc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1, true, w1[sc], cc, false);
#pragma unroll
          for (u32 v = 0u; v < 8u; v++) acc[j][v] += (wd[sc] * dx[v]) * (float)cc[v];
        }
      }
      if (more) X8G_STORE(bf ^ 1u);
      lbarrier();
      bf ^= 1u;
    }
#undef X8G_FETCH
#undef X8G_STORE

    /* Epilogue: spill gate (cols 0..63) & up (cols 64..127) to x8g_lds.y (loop ended with lbarrier) */
#pragma unroll
    for (u32 j = 0u; j < X8_TT; j++)
#pragma unroll
      for (u32 v = 0u; v < 8u; v++) {
        const u32 pj = 16u * j + 2u * v + h;
        if (pj < npp) x8g_lds.y[pj][16u * w + c] = acc[j][v];
      }
    lbarrier();

    /* 8 waves = 4 token streams x 2 Q8_0 blocks (32 dims each = 64 dims total) */
    const u32 blk = w & 1u, wtok = w >> 1, b_idx = (rb >> 5) + blk, nb_eff = eff >> 5;
    for (u32 pj = wtok; pj < npp; pj += 4u) {
      const u32 pid = list[pb + pj];
      const float g = x8g_lds.y[pj][32u * blk + l];
      const float u = x8g_lds.y[pj][64u + 32u * blk + l];
      const float v = g / (1.0f + __builtin_expf(-g)) * u;
      quant_wave(v, b_idx, MQ + (unsigned long)pid * qstr, nb_eff);
    }
  }
}
#endif
#undef X8N
#endif

#if defined(__GFX11__) && !defined(X8_SFX)
/* ie_gemm_x8_f16w: ScatterMoE clamped-FP16 output variant of ie_gemm_x8 (halves yd write traffic 268 -> 134 MB/layer).
 * Clamps epilogue to [-65504, 65504] (single v_med3_f32) so f16 store can never produce Inf/NaN. */
static inline __attribute__((always_inline)) void x8_gemm_f16w(const G u8 *qw, const G f16 *qs, const G u8 *X, G u8 *Y,
                                                               u32 rows, u32 nb, const G u32 *list, u32 p0, u32 p1, u32 ps,
                                                               u32 rb, u32 xs, u32 ys, u32 xdiv, const G float *bias,
                                                               const G u8 *res, u32 rs, u32 tiled) {
  const u32 t0 = tid(), w = t0 >> 5, l = lane(), h = l >> 4, c = l & 15u;
  const u32 rw = rb + w * 16u * X8_RT;
  const u32 wst = tiled ? 512u : 32u, sst = tiled ? 16u : 1u;
  const G u8 *wrow[X8_RT];
  const G f16 *srow[X8_RT];
#pragma unroll
  for (u32 i = 0; i < X8_RT; i++) {
    const u32 r = rw + 16u * i + c, rr = r < rows ? r : rows - 1u;
    const unsigned long bi = tiled ? (unsigned long)(rr >> 4) * nb * 16u + (rr & 15u) : (unsigned long)rr * nb;
    wrow[i] = qw + bi * 32u;
    srow[i] = qs + bi;
  }
  v8i x8z = (v8i)(0);
  __asm__ volatile("" : "+v"(x8z));
  for (u32 pb = p0; pb < p1; pb += X8_TP * ps) {
    const u32 npp = p1 - pb < X8_TP ? p1 - pb : X8_TP;
    const G u8 *xq[X8_NQ];
    u32 lq[X8_NQ], vq[X8_NQ];
#pragma unroll
    for (u32 s = 0; s < X8_NQ; s++) {
      const u32 i = t0 + NT * s, pj = i >> 4, o = i & 15u;
      vq[s] = pj < npp;
      const u32 pid = list ? list[pb + (vq[s] ? pj : 0u)] : pb + pj;
      xq[s] = X + (unsigned long)(pid / xdiv) * xs + o * 16u;
      lq[s] = pj * X8_QS + o * 16u;
    }
    const G float *xd[X8_ND];
    u32 ld[X8_ND], vd[X8_ND];
#pragma unroll
    for (u32 s = 0; s < X8_ND; s++) {
      const u32 i = t0 + NT * s, dk = i / X8_TP, dj = i % X8_TP, dm = dj & 15u;
      vd[s] = i < X8_TP * X8_KB && dj < npp;
      ld[s] = i < X8_TP * X8_KB ? dk * X8_TP + (dj & ~15u) + (dm & 1u) * 8u + (dm >> 1) : ~0u;
      const u32 pid = list ? list[pb + (vd[s] ? dj : 0u)] : pb + dj;
      xd[s] = (const G float *)(X + (unsigned long)(pid / xdiv) * xs + 32u * nb) + dk;
    }
    u32x4 rq[X8_NQ];
    float rd[X8_ND];
#define X8F_FETCH(kb0_)                                                                       \
  do {                                                                                        \
    _Pragma("unroll") for (u32 s = 0; s < X8_NQ; s++) rq[s] = vq[s] ? *(const G u32x4 *)(xq[s] + ((kb0_) << 5)) : (u32x4)(0u); \
    _Pragma("unroll") for (u32 s = 0; s < X8_ND; s++) rd[s] = vd[s] ? xd[s][(kb0_)] : 0.0f;   \
  } while (0)
#define X8F_STORE(bf_)                                                                        \
  do {                                                                                        \
    _Pragma("unroll") for (u32 s = 0; s < X8_NQ; s++) *(LDSP u32x4 *)(x8_q[bf_] + lq[s]) = rq[s]; \
    _Pragma("unroll") for (u32 s = 0; s < X8_ND; s++) if (ld[s] != ~0u) x8_d[bf_][ld[s]] = rd[s]; \
  } while (0)
    f8 acc[X8_RT][X8_TT];
#pragma unroll
    for (u32 i = 0; i < X8_RT; i++)
#pragma unroll
      for (u32 j = 0; j < X8_TT; j++) acc[i][j] = (f8)(0.0f);
    X8F_FETCH(0u);
    X8F_STORE(0u);
    lbarrier();
    x8_v4i w0[X8_PF + 1u][X8_RT], w1[X8_PF + 1u][X8_RT];
    float wd[X8_PF + 1u][X8_RT];
#pragma unroll
    for (u32 q = 0; q < X8_PF; q++)
#pragma unroll
      for (u32 i = 0; i < X8_RT; i++) {
        const u32 g = q < nb ? q : nb - 1u;
        const G u32x4 *p = (const G u32x4 *)(wrow[i] + g * wst);
        w0[q][i] = __builtin_bit_cast(x8_v4i, p[0]), w1[q][i] = __builtin_bit_cast(x8_v4i, p[1]);
        wd[q][i] = (float)srow[i][g * sst];
      }
    u32 bf = 0;
    for (u32 kb0 = 0; kb0 < nb; kb0 += X8_KB) {
      const int more = kb0 + X8_KB < nb;
      if (more) X8F_FETCH(kb0 + X8_KB);
      if (rw < rows)
#pragma unroll
      for (u32 k = 0; k < X8_KB; k++) {
        const u32 sc = k % (X8_PF + 1u), sn = (k + X8_PF) % (X8_PF + 1u);
        const u32 gn = kb0 + k + X8_PF < nb ? kb0 + k + X8_PF : nb - 1u;
#pragma unroll
        for (u32 i = 0; i < X8_RT; i++) {
          const G u32x4 *p = (const G u32x4 *)(wrow[i] + gn * wst);
          w0[sn][i] = __builtin_bit_cast(x8_v4i, p[0]), w1[sn][i] = __builtin_bit_cast(x8_v4i, p[1]);
          wd[sn][i] = (float)srow[i][gn * sst];
        }
#pragma unroll
        for (u32 j = 0; j < X8_TT; j++) {
          if (16u * j >= npp) break;
          const LDSP u8 *ap = x8_q[bf] + (16u * j + c) * X8_QS + (k << 5);
          const x8_v4i a0 = *(const LDSP x8_v4i *)ap, a1 = *(const LDSP x8_v4i *)(ap + 16u);
          const LDSP f32x4 *dp = (const LDSP f32x4 *)(x8_d[bf] + k * X8_TP + 16u * j + 8u * h);
          const f32x4 d0 = dp[0], d1 = dp[1];
          const float dx[8] = {d0.x, d0.y, d0.z, d0.w, d1.x, d1.y, d1.z, d1.w};
#pragma unroll
          for (u32 i = 0; i < X8_RT; i++) {
            v8i cc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0, true, w0[sc][i], x8z, false);
            cc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1, true, w1[sc][i], cc, false);
#pragma unroll
            for (u32 v = 0; v < 8u; v++) acc[i][j][v] += (wd[sc][i] * dx[v]) * (float)cc[v];
          }
        }
      }
      if (more) X8F_STORE(bf ^ 1u);
      lbarrier();
      bf ^= 1u;
    }
#undef X8F_FETCH
#undef X8F_STORE
#pragma unroll
    for (u32 j = 0; j < X8_TT; j++)
#pragma unroll
      for (u32 v = 0; v < 8u; v++) {
        const u32 pj = 16u * j + 2u * v + h;
        if (pj >= npp) continue;
        const u32 pid = list ? list[pb + pj] : pb + pj;
        G f16 *yr = (G f16 *)(Y + (unsigned long)pid * ys);
        const G float *rr = res ? (const G float *)(res + (unsigned long)pid * rs) : 0;
#pragma unroll
        for (u32 i = 0; i < X8_RT; i++) {
          const u32 r = rw + 16u * i + c;
          if (r < rows) {
            float val = epilogue(acc[i][j][v], r, bias, rr);
            val = __builtin_fminf(__builtin_fmaxf(val, -65504.0f), 65504.0f);
            yr[r] = (f16)val;
          }
        }
      }
  }
}

KERNEL ie_gemm_x8_f16w(const G u32 *qw0, const G u16 *qs0, const G u8 *X, G u8 *Y, u32 rows, u32 nb, const G u32 *list,
                       const G u32 *offs, u32 np, u32 qwn, u32 qsn, u32 xs, u32 ys, u32 xdiv, u32 kind, const G u8 *res,
                       u32 rs) {
  const u32 ns = list && np ? np : 1u, e = list ? tokid() / ns : 0u, q = list ? tokid() % ns : 0u;
  const u32 p0 = (list ? offs[e] : 0u) + q * X8_TP, p1 = list ? offs[e + 1u] : np;
  if (p0 >= p1 || wgid() * X8_WR >= rows) return;
  x8_gemm_f16w((const G u8 *)(qw0 + (unsigned long)e * qwn), (const G f16 *)(qs0 + (unsigned long)e * qsn), X, Y, rows, nb,
               list, p0, p1, ns, wgid() * X8_WR, xs, ys, xdiv, 0, res, rs, kind == IE_KIND_Q8T);
}
#endif
#if defined(__GFX11__) && !defined(X8_SFX)
/* === Patch 6: 64-token/pair KB=4 branchless Q8/X8 WMMA GEMMs (zero vmcnt(0) stalls, 20,480 B LDS = 3 WGs/CU) === */
typedef f16 q6_h4 __attribute__((ext_vector_type(4)));
#define Q6_KB 4u
#define Q6_TT 4u
#define Q6_TP 64u
#define Q6_QS (Q6_KB * 32u + 16u) /* 144 B/tok (bank-conflict-free) */
#define Q6_NQ (Q6_TP * Q6_KB * 2u / NT) /* 2 u32x4 pieces/thread */

static LDS u8 q6_q[2][Q6_TP * Q6_QS] __attribute__((aligned(16)));      /* 18,432 B */
static LDS float q6_d[2][Q6_KB * Q6_TP] __attribute__((aligned(16)));   /*  2,048 B -> 20,480 B */

static inline __attribute__((always_inline)) void q6_dense_body(
    const G u32 *qw, const G f16 *qs, const G u8 *xq, G float *y, u32 rows, u32 nb,
    const G float *bias, const G float *res, u32 T, u32 xs, u32 ys, u32 rs, const u32 RT) {
  const u32 WR = 128u * RT;
  const u32 n_tx = (T + Q6_TP - 1u) / Q6_TP;
  const u32 n_ry = (rows + WR - 1u) / WR;
  u32 tx = wgid(), ry = tokid();
  /* MALL-optimal swizzle: when n_ry <= 8 (X > W, e.g. hc_adown/fdown 37.75 MB X vs 2.26 MB W),
   * iterate ry fastest so all row tiles hit X[tx] in L2 while W stays resident in 32 MB MALL. */
  if (n_ry <= 8u && n_tx >= 4u) {
    const u32 lin = ry * n_tx + tx;
    ry = lin % n_ry;
    tx = lin / n_ry;
  }
  const u32 p0 = tx * Q6_TP, rb = ry * WR;
  if (p0 >= T || rb >= rows) return;
  const u32 npp = T - p0 < Q6_TP ? T - p0 : Q6_TP;
  const u32 t0 = tid(), w = t0 >> 5, l = lane(), h = l >> 4, c = l & 15u;
  const u32 rw = rb + w * 16u * RT;
  const G u8 *wrow[2];
  const G f16 *srow[2];
#pragma unroll
  for (u32 i = 0; i < RT; i++) {
    const u32 r = rw + 16u * i + c, rr = r < rows ? r : rows - 1u;
    wrow[i] = (const G u8 *)qw + (unsigned long)rr * nb * 32u;
    srow[i] = qs + (unsigned long)rr * nb;
  }

  /* Branchless X staging pointers: tail lanes safely alias valid token p0 (masked out in epilogue). */
  const G u8 *xp[Q6_NQ];
  u32 lq[Q6_NQ];
#pragma unroll
  for (u32 s = 0; s < Q6_NQ; s++) {
    const u32 i = t0 + NT * s, pj = i >> 3, o = i & 7u;
    xp[s] = xq + (unsigned long)(p0 + (pj < npp ? pj : 0u)) * xs + o * 16u;
    lq[s] = pj * Q6_QS + o * 16u;
  }
  const u32 dk = t0 >> 6, dj = t0 & 63u, dm = dj & 15u;
  const u32 ld = dk * Q6_TP + (dj & ~15u) + (dm & 1u) * 8u + (dm >> 1);
  const G float *xd = (const G float *)(xq + (unsigned long)(p0 + (dj < npp ? dj : 0u)) * xs + 32u * nb) + dk;

  u32x4 rq[Q6_NQ];
  float rd;
#define Q6_FETCH(kb0_)                                                                           \
  do {                                                                                           \
    _Pragma("unroll") for (u32 s = 0; s < Q6_NQ; s++)                                            \
        rq[s] = *(const G u32x4 *)(xp[s] + ((kb0_) << 5));                                       \
    rd = xd[(kb0_)];                                                                             \
  } while (0)
#define Q6_STORE(bf_)                                                                            \
  do {                                                                                           \
    _Pragma("unroll") for (u32 s = 0; s < Q6_NQ; s++)                                            \
        *(LDSP u32x4 *)(q6_q[bf_] + lq[s]) = rq[s];                                              \
    q6_d[bf_][ld] = rd;                                                                          \
  } while (0)

  v8i x8z = (v8i)(0);
  __asm__ volatile("" : "+v"(x8z));
  f8 acc[2][Q6_TT];
#pragma unroll
  for (u32 i = 0; i < RT; i++)
#pragma unroll
    for (u32 j = 0; j < Q6_TT; j++) acc[i][j] = (f8)(0.0f);

  Q6_FETCH(0u);
  Q6_STORE(0u);
  lbarrier();

  x8_v4i w0[2][2], w1[2][2];
  q6_h4 sh[2];
#pragma unroll
  for (u32 i = 0; i < RT; i++) {
    const G u32x4 *p = (const G u32x4 *)wrow[i];
    w0[0][i] = __builtin_bit_cast(x8_v4i, p[0]);
    w1[0][i] = __builtin_bit_cast(x8_v4i, p[1]);
    sh[i] = *(const G q6_h4 *)srow[i];
  }

  u32 bf = 0u;
  for (u32 kb0 = 0u; kb0 < nb; kb0 += Q6_KB) {
    const int more = kb0 + Q6_KB < nb;
    const u32 s_next = more ? Q6_KB : 0u;
    const u32 w_next = more ? (Q6_KB << 5) : 0u;
    if (more) Q6_FETCH(kb0 + Q6_KB);
    if (rw < rows) {
      f32x4 wd4[2];
#pragma unroll
      for (u32 i = 0; i < RT; i++) {
        wd4[i] = __builtin_convertvector(sh[i], f32x4);
        sh[i] = *(const G q6_h4 *)(srow[i] + s_next);
      }
#pragma unroll
      for (u32 k = 0; k < Q6_KB; k++) {
        const u32 sc = k & 1u, sn = sc ^ 1u;
        const u32 w_off = (k + 1u < Q6_KB) ? ((k + 1u) << 5) : w_next;
#pragma unroll
        for (u32 i = 0; i < RT; i++) {
          const G u32x4 *p = (const G u32x4 *)(wrow[i] + w_off);
          w0[sn][i] = __builtin_bit_cast(x8_v4i, p[0]);
          w1[sn][i] = __builtin_bit_cast(x8_v4i, p[1]);
        }
#pragma unroll
        for (u32 j = 0; j < Q6_TT; j++) {
          const LDSP u8 *ap = q6_q[bf] + (16u * j + c) * Q6_QS + (k << 5);
          const x8_v4i a0 = *(const LDSP x8_v4i *)ap, a1 = *(const LDSP x8_v4i *)(ap + 16u);
          const LDSP f32x4 *dp = (const LDSP f32x4 *)(q6_d[bf] + k * Q6_TP + 16u * j + 8u * h);
          const f32x4 d0 = dp[0], d1 = dp[1];
          const float dx[8] = {d0.x, d0.y, d0.z, d0.w, d1.x, d1.y, d1.z, d1.w};
#pragma unroll
          for (u32 i = 0; i < RT; i++) {
            const float wdk = wd4[i][k];
            v8i cc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0, true, w0[sc][i], x8z, false);
            cc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1, true, w1[sc][i], cc, false);
#pragma unroll
            for (u32 v = 0; v < 8u; v++) acc[i][j][v] += (wdk * dx[v]) * (float)cc[v];
            __asm__ volatile("" : "+v"(acc[i][j]));
          }
        }
      }
#pragma unroll
      for (u32 i = 0; i < RT; i++) {
        wrow[i] += Q6_KB * 32u;
        srow[i] += Q6_KB;
      }
    }
    if (more) Q6_STORE(bf ^ 1u);
    lbarrier();
    bf ^= 1u;
  }
#undef Q6_FETCH
#undef Q6_STORE

  float bv[2];
#pragma unroll
  for (u32 i = 0; i < RT; i++) {
    const u32 r = rw + 16u * i + c;
    bv[i] = (bias && r < rows) ? bias[r] : 0.0f;
  }
#pragma unroll
  for (u32 j = 0; j < Q6_TT; j++) {
    if (16u * j >= npp) break;
#pragma clang loop unroll(disable)
    for (u32 v = 0; v < 8u; v++) {
      const u32 pj = 16u * j + 2u * v + h;
      if (pj >= npp) continue;
      const u32 pid = p0 + pj;
      const G float *rr = res ? res + (unsigned long)pid * rs : 0;
#pragma unroll
      for (u32 i = 0; i < RT; i++) {
        const u32 r = rw + 16u * i + c;
        if (r < rows) {
          float val = acc[i][j][v] + bv[i];
          if (rr) val += rr[r];
          y[(unsigned long)pid * ys + r] = val;
        }
      }
    }
  }
}

KERNEL ie_gemm_q8w_128x64(const G u32 *qw, const G f16 *qs, const G u8 *xq, G float *y, u32 rows, u32 nb,
                          const G float *bias, const G float *res, u32 T, u32 xs, u32 ys, u32 rs) {
  q6_dense_body(qw, qs, xq, y, rows, nb, bias, res, T, xs, ys, rs, 1u);
}

KERNEL ie_gemm_q8w_256x64(const G u32 *qw, const G f16 *qs, const G u8 *xq, G float *y, u32 rows, u32 nb,
                          const G float *bias, const G float *res, u32 T, u32 xs, u32 ys, u32 rs) {
  q6_dense_body(qw, qs, xq, y, rows, nb, bias, res, T, xs, ys, rs, 2u);
}

/* MoE gate/up + SwiGLU + Q8_0 (64 pairs/pass, KB=4, unioned 20,480 B LDS = 3 WGs/CU) */
static LDS union {
  struct {
    u8 q[2][Q6_TP * Q6_QS];    /* 18,432 B */
    float d[2][Q6_KB * Q6_TP]; /*  2,048 B -> 20,480 B */
  } s;
  float y[32u][128u];          /* 16,384 B <= 20,480 B */
} x8g64_lds __attribute__((aligned(16)));

KERNEL ie_gemm_x8_gul_64(const G u32 *qw0, const G u16 *qs0, const G u8 *X, G u8 *MQ, u32 eff, u32 nb,
                         const G u32 *list, const G u32 *offs, u32 ns_in, u32 qwn, u32 qsn, u32 xs, u32 qstr,
                         u32 xdiv, u32 kind) {
  const u32 ns = ns_in ? ns_in : 1u, e = tokid() / ns, q = tokid() % ns;
  const u32 p0 = offs[e] + q * Q6_TP, p1 = offs[e + 1u];
  const u32 rb = wgid() * 64u;
  if (p0 >= p1 || rb >= eff) return;
  const u32 t0 = tid(), w = t0 >> 5, l = lane(), h = l >> 4, c = l & 15u;
  const u32 rw = (w >= 4u ? eff : 0u) + rb + (w & 3u) * 16u;
  const u32 tiled = kind == IE_KIND_Q8T;
  const u32 wst = tiled ? 512u : 32u, sst = tiled ? 16u : 1u;
  const G u8 *qw = (const G u8 *)(qw0 + (unsigned long)e * qwn);
  const G f16 *qs = (const G f16 *)(qs0 + (unsigned long)e * qsn);
  const u32 rr = rw + c;
  const unsigned long bi = tiled ? (unsigned long)(rr >> 4) * nb * 16u + (rr & 15u) : (unsigned long)rr * nb;
  const G u8 *wrow = qw + bi * 32u;
  const G f16 *srow = qs + bi;

  v8i x8z = (v8i)(0);
  __asm__ volatile("" : "+v"(x8z));

  for (u32 pb = p0; pb < p1; pb += Q6_TP * ns) {
    if (pb > p0) lbarrier();
    const u32 npp = p1 - pb < Q6_TP ? p1 - pb : Q6_TP;
    const u32 i0 = t0, pj0 = i0 >> 3, o0 = i0 & 7u;
    const u32 lq0 = pj0 * Q6_QS + o0 * 16u;
    const G u8 *xp[Q6_NQ];
#pragma unroll
    for (u32 s = 0; s < Q6_NQ; s++) {
      const u32 pj = pj0 + 32u * s;
      const u32 pid = list[pb + (pj < npp ? pj : 0u)];
      xp[s] = X + (unsigned long)(pid / xdiv) * xs + o0 * 16u;
    }
    const u32 dk = t0 >> 6, dj = t0 & 63u, dm = dj & 15u;
    const u32 ld = dk * Q6_TP + (dj & ~15u) + (dm & 1u) * 8u + (dm >> 1);
    const u32 pid_d = list[pb + (dj < npp ? dj : 0u)];
    const G float *xd = (const G float *)(X + (unsigned long)(pid_d / xdiv) * xs + 32u * nb) + dk;

    u32x4 rq[Q6_NQ];
    float rd;
#define XG64_FETCH(kb0_)                                                                         \
  do {                                                                                           \
    _Pragma("unroll") for (u32 s = 0; s < Q6_NQ; s++)                                            \
        rq[s] = *(const G u32x4 *)(xp[s] + ((kb0_) << 5));                                       \
    rd = xd[(kb0_)];                                                                             \
  } while (0)
#define XG64_STORE(bf_)                                                                          \
  do {                                                                                           \
    *(LDSP u32x4 *)(x8g64_lds.s.q[bf_] + lq0) = rq[0];                                           \
    *(LDSP u32x4 *)(x8g64_lds.s.q[bf_] + lq0 + 32u * Q6_QS) = rq[1];                             \
    x8g64_lds.s.d[bf_][ld] = rd;                                                                 \
  } while (0)

    f8 acc[Q6_TT];
#pragma unroll
    for (u32 j = 0; j < Q6_TT; j++) acc[j] = (f8)(0.0f);

    XG64_FETCH(0u);
    XG64_STORE(0u);
    lbarrier();

    x8_v4i w0[2], w1[2];
    float wd[2];
    {
      const G u32x4 *p = (const G u32x4 *)wrow;
      w0[0] = __builtin_bit_cast(x8_v4i, p[0]);
      w1[0] = __builtin_bit_cast(x8_v4i, p[1]);
      wd[0] = (float)srow[0];
    }

    u32 bf = 0u;
    for (u32 kb0 = 0u; kb0 < nb; kb0 += Q6_KB) {
      const int more = kb0 + Q6_KB < nb;
      const u32 w_next = more ? (Q6_KB * wst) : 0u;
      const u32 s_next = more ? (Q6_KB * sst) : 0u;
      if (more) XG64_FETCH(kb0 + Q6_KB);
#pragma unroll
      for (u32 k = 0; k < Q6_KB; k++) {
        const u32 sc = k & 1u, sn = sc ^ 1u;
        const u32 w_off = (k + 1u < Q6_KB) ? ((k + 1u) * wst) : w_next;
        const u32 s_off = (k + 1u < Q6_KB) ? ((k + 1u) * sst) : s_next;
        const G u32x4 *p = (const G u32x4 *)(wrow + w_off);
        w0[sn] = __builtin_bit_cast(x8_v4i, p[0]);
        w1[sn] = __builtin_bit_cast(x8_v4i, p[1]);
        wd[sn] = (float)srow[s_off];
#pragma unroll
        for (u32 j = 0; j < Q6_TT; j++) {
          const LDSP u8 *ap = x8g64_lds.s.q[bf] + (16u * j + c) * Q6_QS + (k << 5);
          const x8_v4i a0 = *(const LDSP x8_v4i *)ap, a1 = *(const LDSP x8_v4i *)(ap + 16u);
          const LDSP f32x4 *dp = (const LDSP f32x4 *)(x8g64_lds.s.d[bf] + k * Q6_TP + 16u * j + 8u * h);
          const f32x4 d0 = dp[0], d1 = dp[1];
          const float dx[8] = {d0.x, d0.y, d0.z, d0.w, d1.x, d1.y, d1.z, d1.w};
          v8i cc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0, true, w0[sc], x8z, false);
          cc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1, true, w1[sc], cc, false);
#pragma unroll
          for (u32 v = 0; v < 8u; v++) acc[j][v] += (wd[sc] * dx[v]) * (float)cc[v];
          __asm__ volatile("" : "+v"(acc[j]));
        }
      }
      wrow += Q6_KB * wst;
      srow += Q6_KB * sst;
      if (more) XG64_STORE(bf ^ 1u);
      lbarrier();
      bf ^= 1u;
    }
    wrow -= (unsigned long)nb * wst;
    srow -= (unsigned long)nb * sst;
#undef XG64_FETCH
#undef XG64_STORE

    /* Two 32-pair epilogue halves sharing x8g64_lds.y[32][128] (loop ended with lbarrier) */
    const u32 blk = w & 1u, wtok = w >> 1, b_idx = (rb >> 5) + blk, nb_eff = eff >> 5;
    const u32 n0 = npp < 32u ? npp : 32u;
#pragma unroll
    for (u32 j = 0; j < 2u; j++)
#pragma unroll
      for (u32 v = 0; v < 8u; v++) {
        const u32 pj = 16u * j + 2u * v + h;
        if (pj < n0) x8g64_lds.y[pj][16u * w + c] = acc[j][v];
      }
    lbarrier();
    for (u32 pj = wtok; pj < n0; pj += 4u) {
      const u32 pid = list[pb + pj];
      const float g = x8g64_lds.y[pj][32u * blk + l];
      const float u = x8g64_lds.y[pj][64u + 32u * blk + l];
      const float v = g / (1.0f + __builtin_expf(-g)) * u;
      quant_wave(v, b_idx, MQ + (unsigned long)pid * qstr, nb_eff);
    }
    if (npp > 32u) {
      const u32 n1 = npp - 32u;
      lbarrier();
#pragma unroll
      for (u32 j = 0; j < 2u; j++)
#pragma unroll
        for (u32 v = 0; v < 8u; v++) {
          const u32 pj = 16u * j + 2u * v + h;
          if (pj < n1) x8g64_lds.y[pj][16u * w + c] = acc[2u + j][v];
        }
      lbarrier();
      for (u32 pj = wtok; pj < n1; pj += 4u) {
        const u32 pid = list[pb + 32u + pj];
        const float g = x8g64_lds.y[pj][32u * blk + l];
        const float u = x8g64_lds.y[pj][64u + 32u * blk + l];
        const float v = g / (1.0f + __builtin_expf(-g)) * u;
        quant_wave(v, b_idx, MQ + (unsigned long)pid * qstr, nb_eff);
      }
    }
  }
}

/* MoE expert GEMM (128 rows x 64 pairs/pass, KB=4, branchless inner loop, f32 or clamped-f16 output) */
static inline __attribute__((always_inline)) void x8_gemm64_body(
    const G u8 *qw, const G f16 *qs, const G u8 *X, G u8 *Y, u32 rows, u32 nb,
    const G u32 *list, u32 p0, u32 p1, u32 ps, u32 rb, u32 xs, u32 ys, u32 xdiv,
    const G u8 *res, u32 rs, u32 tiled, const int out_f16) {
  const u32 t0 = tid(), w = t0 >> 5, l = lane(), h = l >> 4, c = l & 15u;
  const u32 rw = rb + w * 16u;
  const u32 wst = tiled ? 512u : 32u, sst = tiled ? 16u : 1u;
  const u32 rr = rw + c < rows ? rw + c : rows - 1u;
  const unsigned long bi = tiled ? (unsigned long)(rr >> 4) * nb * 16u + (rr & 15u) : (unsigned long)rr * nb;
  const G u8 *wrow = qw + bi * 32u;
  const G f16 *srow = qs + bi;
  v8i x8z = (v8i)(0);
  __asm__ volatile("" : "+v"(x8z));

  for (u32 pb = p0; pb < p1; pb += Q6_TP * ps) {
    const u32 npp = p1 - pb < Q6_TP ? p1 - pb : Q6_TP;
    const u32 pj0 = t0 >> 3, o0 = t0 & 7u;
    const u32 lq0 = pj0 * Q6_QS + o0 * 16u;
    const G u8 *xp[Q6_NQ];
#pragma unroll
    for (u32 s = 0; s < Q6_NQ; s++) {
      const u32 pj = pj0 + 32u * s;
      const u32 pid = list ? list[pb + (pj < npp ? pj : 0u)] : pb + (pj < npp ? pj : 0u);
      xp[s] = X + (unsigned long)(pid / xdiv) * xs + o0 * 16u;
    }
    const u32 dk = t0 >> 6, dj = t0 & 63u, dm = dj & 15u;
    const u32 ld = dk * Q6_TP + (dj & ~15u) + (dm & 1u) * 8u + (dm >> 1);
    const u32 pid_d = list ? list[pb + (dj < npp ? dj : 0u)] : pb + (dj < npp ? dj : 0u);
    const G float *xd = (const G float *)(X + (unsigned long)(pid_d / xdiv) * xs + 32u * nb) + dk;

    u32x4 rq[Q6_NQ];
    float rd;
#define X864_FETCH(kb0_)                                                                         \
  do {                                                                                           \
    _Pragma("unroll") for (u32 s = 0; s < Q6_NQ; s++)                                            \
        rq[s] = *(const G u32x4 *)(xp[s] + ((kb0_) << 5));                                       \
    rd = xd[(kb0_)];                                                                             \
  } while (0)
#define X864_STORE(bf_)                                                                          \
  do {                                                                                           \
    *(LDSP u32x4 *)(q6_q[bf_] + lq0) = rq[0];                                                    \
    *(LDSP u32x4 *)(q6_q[bf_] + lq0 + 32u * Q6_QS) = rq[1];                                      \
    q6_d[bf_][ld] = rd;                                                                          \
  } while (0)

    f8 acc[Q6_TT];
#pragma unroll
    for (u32 j = 0; j < Q6_TT; j++) acc[j] = (f8)(0.0f);

    X864_FETCH(0u);
    X864_STORE(0u);
    lbarrier();

    x8_v4i w0[2], w1[2];
    float wd[2];
    {
      const G u32x4 *p = (const G u32x4 *)wrow;
      w0[0] = __builtin_bit_cast(x8_v4i, p[0]);
      w1[0] = __builtin_bit_cast(x8_v4i, p[1]);
      wd[0] = (float)srow[0];
    }

    u32 bf = 0u;
    for (u32 kb0 = 0u; kb0 < nb; kb0 += Q6_KB) {
      const int more = kb0 + Q6_KB < nb;
      const u32 w_next = more ? (Q6_KB * wst) : 0u;
      const u32 s_next = more ? (Q6_KB * sst) : 0u;
      if (more) X864_FETCH(kb0 + Q6_KB);
      if (rw < rows) {
#pragma unroll
        for (u32 k = 0; k < Q6_KB; k++) {
          const u32 sc = k & 1u, sn = sc ^ 1u;
          const u32 w_off = (k + 1u < Q6_KB) ? ((k + 1u) * wst) : w_next;
          const u32 s_off = (k + 1u < Q6_KB) ? ((k + 1u) * sst) : s_next;
          const G u32x4 *p = (const G u32x4 *)(wrow + w_off);
          w0[sn] = __builtin_bit_cast(x8_v4i, p[0]);
          w1[sn] = __builtin_bit_cast(x8_v4i, p[1]);
          wd[sn] = (float)srow[s_off];
#pragma unroll
          for (u32 j = 0; j < Q6_TT; j++) {
            const LDSP u8 *ap = q6_q[bf] + (16u * j + c) * Q6_QS + (k << 5);
            const x8_v4i a0 = *(const LDSP x8_v4i *)ap, a1 = *(const LDSP x8_v4i *)(ap + 16u);
            const LDSP f32x4 *dp = (const LDSP f32x4 *)(q6_d[bf] + k * Q6_TP + 16u * j + 8u * h);
            const f32x4 d0 = dp[0], d1 = dp[1];
            const float dx[8] = {d0.x, d0.y, d0.z, d0.w, d1.x, d1.y, d1.z, d1.w};
            v8i cc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0, true, w0[sc], x8z, false);
            cc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1, true, w1[sc], cc, false);
#pragma unroll
            for (u32 v = 0; v < 8u; v++) acc[j][v] += (wd[sc] * dx[v]) * (float)cc[v];
            __asm__ volatile("" : "+v"(acc[j]));
          }
        }
        wrow += Q6_KB * wst;
        srow += Q6_KB * sst;
      }
      if (more) X864_STORE(bf ^ 1u);
      lbarrier();
      bf ^= 1u;
    }
    if (rw < rows) {
      wrow -= (unsigned long)nb * wst;
      srow -= (unsigned long)nb * sst;
    }
#undef X864_FETCH
#undef X864_STORE

    const u32 r_out = rw + c;
#pragma unroll
    for (u32 j = 0; j < Q6_TT; j++) {
      if (16u * j >= npp) break;
#pragma clang loop unroll(disable)
      for (u32 v = 0; v < 8u; v++) {
        const u32 pj = 16u * j + 2u * v + h;
        if (pj >= npp) continue;
        const u32 pid = list ? list[pb + pj] : pb + pj;
        if (r_out < rows) {
          float val = acc[j][v];
          if (!out_f16 && res) val += ((const G float *)(res + (unsigned long)pid * rs))[r_out];
          if (out_f16) {
            val = __builtin_fminf(__builtin_fmaxf(val, -65504.0f), 65504.0f);
            ((G f16 *)(Y + (unsigned long)pid * ys))[r_out] = (f16)val;
          } else {
            ((G float *)(Y + (unsigned long)pid * ys))[r_out] = val;
          }
        }
      }
    }
  }
}

KERNEL ie_gemm_x8_64(const G u32 *qw0, const G u16 *qs0, const G u8 *X, G u8 *Y, u32 rows, u32 nb,
                     const G u32 *list, const G u32 *offs, u32 np, u32 qwn, u32 qsn, u32 xs, u32 ys,
                     u32 xdiv, u32 kind, const G u8 *res, u32 rs) {
  const u32 ns = list && np ? np : 1u, e = list ? tokid() / ns : 0u, q = list ? tokid() % ns : 0u;
  const u32 p0 = (list ? offs[e] : 0u) + q * Q6_TP, p1 = list ? offs[e + 1u] : np;
  if (p0 >= p1 || wgid() * 128u >= rows) return;
  x8_gemm64_body((const G u8 *)(qw0 + (unsigned long)e * qwn), (const G f16 *)(qs0 + (unsigned long)e * qsn),
                 X, Y, rows, nb, list, p0, p1, ns, wgid() * 128u, xs, ys, xdiv, res, rs, kind == IE_KIND_Q8T, 0);
}

KERNEL ie_gemm_x8_f16w_64(const G u32 *qw0, const G u16 *qs0, const G u8 *X, G u8 *Y, u32 rows, u32 nb,
                          const G u32 *list, const G u32 *offs, u32 np, u32 qwn, u32 qsn, u32 xs, u32 ys,
                          u32 xdiv, u32 kind, const G u8 *res, u32 rs) {
  const u32 ns = list && np ? np : 1u, e = list ? tokid() / ns : 0u, q = list ? tokid() % ns : 0u;
  const u32 p0 = (list ? offs[e] : 0u) + q * Q6_TP, p1 = list ? offs[e + 1u] : np;
  if (p0 >= p1 || wgid() * 128u >= rows) return;
  x8_gemm64_body((const G u8 *)(qw0 + (unsigned long)e * qwn), (const G f16 *)(qs0 + (unsigned long)e * qsn),
                 X, Y, rows, nb, list, p0, p1, ns, wgid() * 128u, xs, ys, xdiv, res, rs, kind == IE_KIND_Q8T, 1);
}
#endif
#if defined(__GFX11__) && !defined(X8_SFX) && !defined(X8_SFX2)
/* ie_hc_upmix_rn_v2 / _nt: unrolled branchless k=0..7 WMMA + burst 4-token NT rn preload (16 loads in flight)
 * + 23-bit accurate rcpf+NR sigmoid. 95 VGPRs = 16 waves/SIMD (3 WGs/CU), 19,456 B LDS, 0 spills. */
typedef f16 urn_h4 __attribute__((ext_vector_type(4)));

static inline __attribute__((always_inline)) float urn_fast_sigmoid(float x) {
  const float xc = __builtin_fminf(__builtin_fmaxf(x, -88.0f), 88.0f);
  const float d = 1.0f + __builtin_exp2f(-xc * 1.4426950408889634f);
  const float r = __builtin_amdgcn_rcpf(d);
  return r * (2.0f - d * r);
}

static inline __attribute__((always_inline)) void hc_upmix_rn_v2_body(
    const G u32 *qw, const G f16 *qs, const G u8 *xq, u32 xs, const G float *rn, u32 rns,
    const G float *nw, const G float *rs_inv, u32 rsis, G float *out, u32 bs, G u8 *qo, u32 qstr,
    u32 n, float escale, u32 T, const int nt_rn) {
  const u32 d0 = wgid() * 32u, p0 = tokid() * URN_TP;
  if (p0 >= T) return;
  const u32 np = T - p0 < URN_TP ? T - p0 : URN_TP;
  const u32 t0 = tid(), w = t0 >> 5, l = lane(), h = l >> 4, c = l & 15u;
  const u32 rw = (w >> 1) * n + d0 + (w & 1u) * 16u;
  const G u8 *wrow = (const G u8 *)qw + (unsigned long)(rw + c) * 8u * 32u;
  const G f16 *srow = qs + (unsigned long)(rw + c) * 8u;

  u32x4 rq[URN_NQ];
  float rd[URN_ND];
#pragma unroll
  for (u32 s = 0; s < URN_NQ; s++) {
    const u32 i = t0 + NT * s, pj = i >> 4, o = i & 15u;
    rq[s] = *(const G u32x4 *)(xq + (unsigned long)(p0 + (pj < np ? pj : 0u)) * xs + o * 16u);
  }
#pragma unroll
  for (u32 s = 0; s < URN_ND; s++) {
    const u32 i = t0 + NT * s, dk = i >> 6, dj = i & 63u;
    rd[s] = ((const G float *)(xq + (unsigned long)(p0 + (dj < np ? dj : 0u)) * xs + 256u))[dk];
  }
  const urn_h4 sh0 = *(const G urn_h4 *)srow;
  const urn_h4 sh1 = *(const G urn_h4 *)(srow + 4u);
  const G u32x4 *wp0 = (const G u32x4 *)wrow;
  x8_v4i w0c = __builtin_bit_cast(x8_v4i, wp0[0]);
  x8_v4i w1c = __builtin_bit_cast(x8_v4i, wp0[1]);

#pragma unroll
  for (u32 s = 0; s < URN_NQ; s++) {
    const u32 i = t0 + NT * s, pj = i >> 4, o = i & 15u;
    *(LDSP u32x4 *)(urn_lds.s.q + pj * URN_QS + o * 16u) = rq[s];
  }
#pragma unroll
  for (u32 s = 0; s < URN_ND; s++) {
    const u32 i = t0 + NT * s, dk = i >> 6, dj = i & 63u, dm = dj & 15u;
    const u32 ld = dk * URN_TP + (dj & ~15u) + (dm & 1u) * 8u + (dm >> 1);
    urn_lds.s.d[ld] = rd[s];
  }
  const f32x4 wd0 = __builtin_convertvector(sh0, f32x4);
  const f32x4 wd1 = __builtin_convertvector(sh1, f32x4);
  const float wda[8] = {wd0.x, wd0.y, wd0.z, wd0.w, wd1.x, wd1.y, wd1.z, wd1.w};

  v8i x8z = (v8i)(0);
  __asm__ volatile("" : "+v"(x8z));
  f8 acc[URN_TT];
#pragma unroll
  for (u32 j = 0; j < URN_TT; j++) acc[j] = (f8)(0.0f);
  lbarrier();

  x8_v4i w0b[2], w1b[2];
  w0b[0] = w0c;
  w1b[0] = w1c;
#pragma unroll
  for (u32 k = 0; k < URN_KB; k++) {
    const u32 sc = k & 1u, sn = sc ^ 1u;
    if (k + 1u < URN_KB) {
      const G u32x4 *p = (const G u32x4 *)(wrow + ((k + 1u) << 5));
      w0b[sn] = __builtin_bit_cast(x8_v4i, p[0]);
      w1b[sn] = __builtin_bit_cast(x8_v4i, p[1]);
    }
    const float wdk = wda[k];
#pragma unroll
    for (u32 j = 0; j < URN_TT; j++) {
      const LDSP u8 *ap = urn_lds.s.q + (16u * j + c) * URN_QS + (k << 5);
      const x8_v4i a0 = *(const LDSP x8_v4i *)ap, a1 = *(const LDSP x8_v4i *)(ap + 16u);
      const LDSP f32x4 *dp = (const LDSP f32x4 *)(urn_lds.s.d + k * URN_TP + 16u * j + 8u * h);
      const f32x4 d0 = dp[0], d1 = dp[1];
      const float dx[8] = {d0.x, d0.y, d0.z, d0.w, d1.x, d1.y, d1.z, d1.w};
      v8i cc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0, true, w0b[sc], x8z, false);
      cc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1, true, w1b[sc], cc, false);
#pragma unroll
      for (u32 v = 0; v < 8u; v++) acc[j][v] += (wdk * dx[v]) * (float)cc[v];
      __asm__ volatile("" : "+v"(acc[j]));
    }
  }

  float nwv[4];
#pragma unroll
  for (u32 s = 0; s < 4u; s++) nwv[s] = nw[s * n + d0 + l];

  lbarrier();
#pragma unroll
  for (u32 j = 0; j < 2u; j++)
#pragma unroll
    for (u32 v = 0; v < 8u; v++) {
      const u32 pj = 16u * j + 2u * v + h;
      if (pj < np) urn_lds.y[pj][16u * w + c] = acc[j][v];
    }
  float rv[4][4];
  f32x4 ri[4];
#pragma unroll
  for (u32 i = 0; i < 4u; i++) {
    const u32 pj = w + 8u * i, tv = p0 + (pj < np ? pj : 0u);
    const G float *rnp = (const G float *)((const G u8 *)rn + (unsigned long)tv * rns) + d0 + l;
    ri[i] = *(const G f32x4 *)((const G u8 *)rs_inv + (unsigned long)tv * rsis);
#pragma unroll
    for (u32 s = 0; s < 4u; s++)
      rv[i][s] = nt_rn ? __builtin_nontemporal_load(rnp + s * n) : rnp[s * n];
  }
  lbarrier();
#pragma unroll
  for (u32 i = 0; i < 4u; i++) {
    const u32 pj = w + 8u * i, t = p0 + pj;
    if (pj >= np) break;
    const float ria[4] = {ri[i].x, ri[i].y, ri[i].z, ri[i].w};
    float sum = 0.0f;
#pragma unroll
    for (u32 s = 0; s < 4u; s++) {
      const float xn_v = rv[i][s] * (ria[s] * nwv[s]);
      sum = __builtin_fmaf(xn_v, urn_fast_sigmoid(urn_lds.y[pj][32u * s + l]), sum);
    }
    const float yv = sum * escale;
    ((G float *)((G u8 *)out + (unsigned long)t * bs))[d0 + l] = yv;
    if (qo) quant_wave(yv, (d0 + l) >> 5, qo + (unsigned long)t * qstr, n >> 5);
  }

  if (np > 32u) {
    lbarrier();
#pragma unroll
    for (u32 j = 0; j < 2u; j++)
#pragma unroll
      for (u32 v = 0; v < 8u; v++) {
        const u32 pj = 32u + 16u * j + 2u * v + h;
        if (pj < np) urn_lds.y[pj - 32u][16u * w + c] = acc[2u + j][v];
      }
#pragma unroll
    for (u32 i = 0; i < 4u; i++) {
      const u32 pj = 32u + w + 8u * i, tv = p0 + (pj < np ? pj : 0u);
      const G float *rnp = (const G float *)((const G u8 *)rn + (unsigned long)tv * rns) + d0 + l;
      ri[i] = *(const G f32x4 *)((const G u8 *)rs_inv + (unsigned long)tv * rsis);
#pragma unroll
      for (u32 s = 0; s < 4u; s++)
        rv[i][s] = nt_rn ? __builtin_nontemporal_load(rnp + s * n) : rnp[s * n];
    }
    lbarrier();
#pragma unroll
    for (u32 i = 0; i < 4u; i++) {
      const u32 pj = 32u + w + 8u * i, t = p0 + pj;
      if (pj >= np) break;
      const float ria[4] = {ri[i].x, ri[i].y, ri[i].z, ri[i].w};
      float sum = 0.0f;
#pragma unroll
      for (u32 s = 0; s < 4u; s++) {
        const float xn_v = rv[i][s] * (ria[s] * nwv[s]);
        sum = __builtin_fmaf(xn_v, urn_fast_sigmoid(urn_lds.y[pj - 32u][32u * s + l]), sum);
      }
      const float yv = sum * escale;
      ((G float *)((G u8 *)out + (unsigned long)t * bs))[d0 + l] = yv;
      if (qo) quant_wave(yv, (d0 + l) >> 5, qo + (unsigned long)t * qstr, n >> 5);
    }
  }
}


/* decode-mk: Fused T=2..8 ie_hc_silu + URN_TT=1 WMMA ie_hc_upmix_rn (IE_HC_UPMIX_T8=1 temporal / =2 NT qw).
 * 4,864 B LDS (4x smaller -> all 64 WGs resident!), 16 WMMAs (4x fewer!), 2 lbarriers, 8x b128 bursts,
 * temporal coalesced rn reads (L2/MALL hit!), 0-ULP BITWISE EXACT vs ie_hc_silu + ie_hc_upmix_rn_v2_nt! */
static LDS union {
  struct {
    u8 q[16u * URN_QS];  /* 4,352 B */
    float d[8u * 16u];   /*   512 B -> 4,864 B total */
  } s;
  float y[8u][128u];     /* 4,096 B (unioned) */
} urn8_lds __attribute__((aligned(16)));

static inline __attribute__((always_inline)) void hc_upmix_rn_t8_body(
    const G float *lo, u32 los, float sescale, const G u32 *qw, const G f16 *qs,
    const G float *rn, u32 rns, const G float *nw, const G float *rs_inv, u32 rsis,
    G float *out, u32 bs, G u8 *qo, u32 qstr, u32 n, float mescale, u32 T, const int nt_qw) {
  const u32 d0 = wgid() * 32u;
  const u32 t0 = tid(), w = t0 >> 5, l = lane(), h = l >> 4, c = l & 15u;
  const u32 rw = (w >> 1) * n + d0 + (w & 1u) * 16u;
  const G u32x4 *wp = (const G u32x4 *)((const G u8 *)qw + (unsigned long)(rw + c) * 8u * 32u);
  const G f16 *srow = qs + (unsigned long)(rw + c) * 8u;

  /* 1. Issue scales + k=0..1 (4 x b128) BEFORE silu+quant & lbarrier()! */
  const urn_h4 sh0 = *(const G urn_h4 *)srow;
  const urn_h4 sh1 = *(const G urn_h4 *)(srow + 4u);
  x8_v4i w0b[2], w1b[2];
  w0b[0] = __builtin_bit_cast(x8_v4i, nt_qw ? __builtin_nontemporal_load(wp + 0u) : wp[0u]);
  w1b[0] = __builtin_bit_cast(x8_v4i, nt_qw ? __builtin_nontemporal_load(wp + 1u) : wp[1u]);

  /* 2. Fused ie_hc_silu + Q8 quant for all T <= 8 tokens directly into urn8_lds.s (exact WMMA layout!) */
  if (w < T) {
    const G float *lt = (const G float *)((const G u8 *)lo + (unsigned long)w * los);
    LDSP i8 *qp = (LDSP i8 *)(urn8_lds.s.q + w * URN_QS);
    const u32 d_off = (w & 1u) * 8u + (w >> 1);
#pragma clang loop unroll(disable)
    for (u32 blk = 0u; blk < 8u; blk++) {
      const float v = lt[blk * 32u + l] * sescale;
      const float yv = v / (1.0f + __builtin_expf(-v));
      const float amax = wave_max_pos(__builtin_fabsf(yv));
      const float d = amax / 127.0f;
      const int qi = d != 0.0f ? (int)__builtin_roundf(yv / d) : 0;
      qp[blk * 32u + l] = (i8)qi;
      if (l == 0u) urn8_lds.s.d[blk * 16u + d_off] = d;
    }
  }
  const f32x4 wd0 = __builtin_convertvector(sh0, f32x4);
  const f32x4 wd1 = __builtin_convertvector(sh1, f32x4);
  const float wda[8] = {wd0.x, wd0.y, wd0.z, wd0.w, wd1.x, wd1.y, wd1.z, wd1.w};
  lbarrier();

  /* 3. Double-buffered k=0..7 WMMA (URN_TT=1, v=0..3 only!) at <= 80 VGPRs (w=16, 4x smaller than v2_nt)! */
  v8i x8z = (v8i)(0);
  __asm__ volatile("" : "+v"(x8z));
  f32x4 acc = (f32x4)(0.0f);

#pragma unroll
  for (u32 k = 0u; k < 8u; k++) {
    const u32 cur = k & 1u, nxt = cur ^ 1u;
    if (k + 1u < 8u) {
      w0b[nxt] = __builtin_bit_cast(x8_v4i, nt_qw ? __builtin_nontemporal_load(wp + 2u * (k + 1u))      : wp[2u * (k + 1u)]);
      w1b[nxt] = __builtin_bit_cast(x8_v4i, nt_qw ? __builtin_nontemporal_load(wp + 2u * (k + 1u) + 1u) : wp[2u * (k + 1u) + 1u]);
    }
    const LDSP u8 *ap = urn8_lds.s.q + c * URN_QS + (k << 5);
    const x8_v4i a0 = *(const LDSP x8_v4i *)ap, a1 = *(const LDSP x8_v4i *)(ap + 16u);
    const f32x4 d0v = *(const LDSP f32x4 *)(urn8_lds.s.d + k * 16u + 8u * h);
    v8i cc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0, true, w0b[cur], x8z, false);
    cc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1, true, w1b[cur], cc, false);
    const float wdk = wda[k];
    acc.x += (wdk * d0v.x) * (float)cc[0];
    acc.y += (wdk * d0v.y) * (float)cc[1];
    acc.z += (wdk * d0v.z) * (float)cc[2];
    acc.w += (wdk * d0v.w) * (float)cc[3];
    __asm__ volatile("" : "+v"(acc));
  }

  /* 4. Preload temporal rn + nw for wave w (1 token/wave!) while synchronizing urn8_lds.y */
  float nwv[4], rv[4];
  f32x4 ri = (f32x4)(0.0f);
  if (w < T) {
    const G float *rnp = (const G float *)((const G u8 *)rn + (unsigned long)w * rns) + d0 + l;
    ri = *(const G f32x4 *)((const G u8 *)rs_inv + (unsigned long)w * rsis);
#pragma unroll
    for (u32 s = 0; s < 4u; s++) {
      rv[s] = rnp[s * n];
      nwv[s] = nw[s * n + d0 + l];
    }
  }
  lbarrier();
  const float acca[4] = {acc.x, acc.y, acc.z, acc.w};
#pragma unroll
  for (u32 v = 0; v < 4u; v++) {
    const u32 pj = 2u * v + h;
    if (pj < T) urn8_lds.y[pj][16u * w + c] = acca[v];
  }
  lbarrier();
  if (w < T) {
    const float ria[4] = {ri.x, ri.y, ri.z, ri.w};
    float sum = 0.0f;
#pragma unroll
    for (u32 s = 0; s < 4u; s++) {
      const float xn_v = rv[s] * (ria[s] * nwv[s]);
      sum = __builtin_fmaf(xn_v, urn_fast_sigmoid(urn8_lds.y[w][32u * s + l]), sum);
    }
    const float yv = sum * mescale;
    if (out) ((G float *)((G u8 *)out + (unsigned long)w * bs))[d0 + l] = yv;
    if (qo) quant_wave(yv, (d0 + l) >> 5, qo + (unsigned long)w * qstr, n >> 5);
  }
}

KERNEL ie_hc_upmix_rn_t8(const G float *lo, u32 los, float sescale, const G u32 *qw, const G f16 *qs,
                         const G float *rn, u32 rns, const G float *nw, const G float *rs_inv, u32 rsis,
                         G float *out, u32 bs, G u8 *qo, u32 qstr, u32 n, float mescale, u32 T) {
  hc_upmix_rn_t8_body(lo, los, sescale, qw, qs, rn, rns, nw, rs_inv, rsis, out, bs, qo, qstr, n, mescale, T, 0);
}

KERNEL ie_hc_upmix_rn_t8_nt(const G float *lo, u32 los, float sescale, const G u32 *qw, const G f16 *qs,
                            const G float *rn, u32 rns, const G float *nw, const G float *rs_inv, u32 rsis,
                            G float *out, u32 bs, G u8 *qo, u32 qstr, u32 n, float mescale, u32 T) {
  hc_upmix_rn_t8_body(lo, los, sescale, qw, qs, rn, rns, nw, rs_inv, rsis, out, bs, qo, qstr, n, mescale, T, 1);
}


/* decode-mk: Fused T=9..16 ie_hc_silu + URN_TT=1 WMMA ie_hc_upmix_rn (IE_HC_UPMIX_T8=1 temporal / =2 NT qw).
 * SAME 16 WMMAs & 64-WG grid as t8 (cc[0..7] computes all 16 tokens in 1 pass!), 8,192 B LDS (w=16),
 * -80 ie_hc_silu launches/step, 0-ULP BITWISE EXACT vs ie_hc_silu + ie_hc_upmix_rn_v2_nt! */
static LDS union {
  struct {
    u8 q[16u * URN_QS];  /* 4,352 B */
    float d[8u * 16u];   /*   512 B */
  } s;
  float y[16u][128u];    /* 8,192 B (unioned -> 8,192 B total!) */
} urn16_lds __attribute__((aligned(16)));

static inline __attribute__((always_inline)) void hc_upmix_rn_t16_body(
    const G float *lo, u32 los, float sescale, const G u32 *qw, const G f16 *qs,
    const G float *rn, u32 rns, const G float *nw, const G float *rs_inv, u32 rsis,
    G float *out, u32 bs, G u8 *qo, u32 qstr, u32 n, float mescale, u32 T, const int nt_qw) {
  const u32 d0 = wgid() * 32u;
  const u32 t0 = tid(), w = t0 >> 5, l = lane(), h = l >> 4, c = l & 15u;
  const u32 rw = (w >> 1) * n + d0 + (w & 1u) * 16u;
  const G u32x4 *wp = (const G u32x4 *)((const G u8 *)qw + (unsigned long)(rw + c) * 8u * 32u);
  const G f16 *srow = qs + (unsigned long)(rw + c) * 8u;

  const urn_h4 sh0 = *(const G urn_h4 *)srow;
  const urn_h4 sh1 = *(const G urn_h4 *)(srow + 4u);
  x8_v4i w0b[2], w1b[2];
  w0b[0] = __builtin_bit_cast(x8_v4i, nt_qw ? __builtin_nontemporal_load(wp + 0u) : wp[0u]);
  w1b[0] = __builtin_bit_cast(x8_v4i, nt_qw ? __builtin_nontemporal_load(wp + 1u) : wp[1u]);

  /* Fused ie_hc_silu + Q8 quant for all T <= 16 tokens directly into urn16_lds.s (exact WMMA layout!) */
  for (u32 tok = w; tok < T; tok += 8u) {
    const G float *lt = (const G float *)((const G u8 *)lo + (unsigned long)tok * los);
    LDSP i8 *qp = (LDSP i8 *)(urn16_lds.s.q + tok * URN_QS);
    const u32 d_off = (tok & 1u) * 8u + (tok >> 1);
#pragma clang loop unroll(disable)
    for (u32 blk = 0u; blk < 8u; blk++) {
      const float v = lt[blk * 32u + l] * sescale;
      const float yv = v / (1.0f + __builtin_expf(-v));
      const float amax = wave_max_pos(__builtin_fabsf(yv));
      const float d = amax / 127.0f;
      const int qi = d != 0.0f ? (int)__builtin_roundf(yv / d) : 0;
      qp[blk * 32u + l] = (i8)qi;
      if (l == 0u) urn16_lds.s.d[blk * 16u + d_off] = d;
    }
  }
  const f32x4 wd0 = __builtin_convertvector(sh0, f32x4);
  const f32x4 wd1 = __builtin_convertvector(sh1, f32x4);
  const float wda[8] = {wd0.x, wd0.y, wd0.z, wd0.w, wd1.x, wd1.y, wd1.z, wd1.w};
  lbarrier();

  /* Double-buffered k=0..7 WMMA computing ALL 16 tokens (cc[0..3] -> acc0, cc[4..7] -> acc1)! */
  v8i x8z = (v8i)(0);
  __asm__ volatile("" : "+v"(x8z));
  f32x4 acc0 = (f32x4)(0.0f), acc1 = (f32x4)(0.0f);

#pragma unroll
  for (u32 k = 0u; k < 8u; k++) {
    const u32 cur = k & 1u, nxt = cur ^ 1u;
    if (k + 1u < 8u) {
      w0b[nxt] = __builtin_bit_cast(x8_v4i, nt_qw ? __builtin_nontemporal_load(wp + 2u * (k + 1u))      : wp[2u * (k + 1u)]);
      w1b[nxt] = __builtin_bit_cast(x8_v4i, nt_qw ? __builtin_nontemporal_load(wp + 2u * (k + 1u) + 1u) : wp[2u * (k + 1u) + 1u]);
    }
    const LDSP u8 *ap = urn16_lds.s.q + c * URN_QS + (k << 5);
    const x8_v4i a0 = *(const LDSP x8_v4i *)ap, a1 = *(const LDSP x8_v4i *)(ap + 16u);
    const LDSP f32x4 *dp = (const LDSP f32x4 *)(urn16_lds.s.d + k * 16u + 8u * h);
    const f32x4 d0v = dp[0], d1v = dp[1];
    v8i cc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0, true, w0b[cur], x8z, false);
    cc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1, true, w1b[cur], cc, false);
    const float wdk = wda[k];
    acc0.x += (wdk * d0v.x) * (float)cc[0];
    acc0.y += (wdk * d0v.y) * (float)cc[1];
    acc0.z += (wdk * d0v.z) * (float)cc[2];
    acc0.w += (wdk * d0v.w) * (float)cc[3];
    acc1.x += (wdk * d1v.x) * (float)cc[4];
    acc1.y += (wdk * d1v.y) * (float)cc[5];
    acc1.z += (wdk * d1v.z) * (float)cc[6];
    acc1.w += (wdk * d1v.w) * (float)cc[7];
    __asm__ volatile("" : "+v"(acc0), "+v"(acc1));
  }

  float nwv[4], rv0[4], rv1[4];
  f32x4 ri0 = (f32x4)(0.0f), ri1 = (f32x4)(0.0f);
#pragma unroll
  for (u32 s = 0; s < 4u; s++) nwv[s] = nw[s * n + d0 + l];
  if (w < T) {
    const G float *rnp = (const G float *)((const G u8 *)rn + (unsigned long)w * rns) + d0 + l;
    ri0 = *(const G f32x4 *)((const G u8 *)rs_inv + (unsigned long)w * rsis);
#pragma unroll
    for (u32 s = 0; s < 4u; s++) rv0[s] = rnp[s * n];
  }
  if (w + 8u < T) {
    const G float *rnp = (const G float *)((const G u8 *)rn + (unsigned long)(w + 8u) * rns) + d0 + l;
    ri1 = *(const G f32x4 *)((const G u8 *)rs_inv + (unsigned long)(w + 8u) * rsis);
#pragma unroll
    for (u32 s = 0; s < 4u; s++) rv1[s] = rnp[s * n];
  }
  lbarrier();
  const float acca[8] = {acc0.x, acc0.y, acc0.z, acc0.w, acc1.x, acc1.y, acc1.z, acc1.w};
#pragma unroll
  for (u32 v = 0; v < 8u; v++) {
    const u32 pj = 2u * v + h;
    if (pj < T) urn16_lds.y[pj][16u * w + c] = acca[v];
  }
  lbarrier();
  if (w < T) {
    const float ria[4] = {ri0.x, ri0.y, ri0.z, ri0.w};
    float sum = 0.0f;
#pragma unroll
    for (u32 s = 0; s < 4u; s++) {
      const float xn_v = rv0[s] * (ria[s] * nwv[s]);
      sum = __builtin_fmaf(xn_v, urn_fast_sigmoid(urn16_lds.y[w][32u * s + l]), sum);
    }
    const float yv = sum * mescale;
    if (out) ((G float *)((G u8 *)out + (unsigned long)w * bs))[d0 + l] = yv;
    if (qo) quant_wave(yv, (d0 + l) >> 5, qo + (unsigned long)w * qstr, n >> 5);
  }
  if (w + 8u < T) {
    const u32 tok = w + 8u;
    const float ria[4] = {ri1.x, ri1.y, ri1.z, ri1.w};
    float sum = 0.0f;
#pragma unroll
    for (u32 s = 0; s < 4u; s++) {
      const float xn_v = rv1[s] * (ria[s] * nwv[s]);
      sum = __builtin_fmaf(xn_v, urn_fast_sigmoid(urn16_lds.y[tok][32u * s + l]), sum);
    }
    const float yv = sum * mescale;
    if (out) ((G float *)((G u8 *)out + (unsigned long)tok * bs))[d0 + l] = yv;
    if (qo) quant_wave(yv, (d0 + l) >> 5, qo + (unsigned long)tok * qstr, n >> 5);
  }
}

KERNEL ie_hc_upmix_rn_t16(const G float *lo, u32 los, float sescale, const G u32 *qw, const G f16 *qs,
                          const G float *rn, u32 rns, const G float *nw, const G float *rs_inv, u32 rsis,
                          G float *out, u32 bs, G u8 *qo, u32 qstr, u32 n, float mescale, u32 T) {
  hc_upmix_rn_t16_body(lo, los, sescale, qw, qs, rn, rns, nw, rs_inv, rsis, out, bs, qo, qstr, n, mescale, T, 0);
}

KERNEL ie_hc_upmix_rn_t16_nt(const G float *lo, u32 los, float sescale, const G u32 *qw, const G f16 *qs,
                             const G float *rn, u32 rns, const G float *nw, const G float *rs_inv, u32 rsis,
                             G float *out, u32 bs, G u8 *qo, u32 qstr, u32 n, float mescale, u32 T) {
  hc_upmix_rn_t16_body(lo, los, sescale, qw, qs, rn, rns, nw, rs_inv, rsis, out, bs, qo, qstr, n, mescale, T, 1);
}

KERNEL ie_hc_upmix_rn_v2(const G u32 *qw, const G f16 *qs, const G u8 *xq, u32 xs, const G float *rn, u32 rns,
                         const G float *nw, const G float *rs_inv, u32 rsis, G float *out, u32 bs, G u8 *qo, u32 qstr,
                         u32 n, float escale, u32 T) {
  hc_upmix_rn_v2_body(qw, qs, xq, xs, rn, rns, nw, rs_inv, rsis, out, bs, qo, qstr, n, escale, T, 0);
}

KERNEL ie_hc_upmix_rn_v2_nt(const G u32 *qw, const G f16 *qs, const G u8 *xq, u32 xs, const G float *rn, u32 rns,
                            const G float *nw, const G float *rs_inv, u32 rsis, G float *out, u32 bs, G u8 *qo, u32 qstr,
                            u32 n, float escale, u32 T) {
  hc_upmix_rn_v2_body(qw, qs, xq, xs, rn, rns, nw, rs_inv, rsis, out, bs, qo, qstr, n, escale, T, 1);
}
#endif
#if defined(__GFX11__) && !defined(X8_SFX)
/* === Patch 8: Q8_0 -> FP16 WMMA GEMMs (subnormal-safe 0x4800 bit-trick, 3 WGs/CU, 0 spills) === */
typedef f16 qf_h2 __attribute__((ext_vector_type(2)));
typedef f16 qf_h16 __attribute__((ext_vector_type(16)));

static inline __attribute__((always_inline)) qf_h16 qf_i8x16_to_h16(u32x4 q, f16 amax_h) {
  const qf_h2 w2 = (qf_h2){amax_h, amax_h};
  const qf_h2 off2 = (qf_h2){(f16)-9.0f, (f16)-9.0f};
  u32 out[8];
#pragma unroll
  for (u32 m = 0u; m < 4u; m++) {
    const u32 u = q[m] ^ 0x80808080u;
    const u32 p0 = __builtin_amdgcn_perm(0x48484848u, u, 0x05010400u);
    const u32 p1 = __builtin_amdgcn_perm(0x48484848u, u, 0x07030602u);
    const qf_h2 h0 = (__builtin_bit_cast(qf_h2, p0) + off2) * w2;
    const qf_h2 h1 = (__builtin_bit_cast(qf_h2, p1) + off2) * w2;
    out[2u * m + 0u] = __builtin_bit_cast(u32, h0);
    out[2u * m + 1u] = __builtin_bit_cast(u32, h1);
  }
  return __builtin_bit_cast(qf_h16, out);
}

static inline __attribute__((always_inline)) f16 qf_scale128(float d) {
  const float a = __builtin_fminf(__builtin_fmaxf(d * 128.0f, -65504.0f), 65504.0f);
  return (f16)a;
}

/* 1. Dense 128x64 Q8_0 -> FP16 WMMA (KB=2 -> 18,432 B LDS = 3 WGs/CU, 102 VGPRs = 12w) */
#define QF_KB 2u
#define QF_TT 4u
#define QF_TP 64u
#define QF_STR 72u
static LDS f16 qf_x[2][QF_TP][QF_STR] __attribute__((aligned(16))); /* 18,432 B */

KERNEL ie_gemm_q8w_f16m(const G u32 *qw, const G f16 *qs, const G u8 *xq, G float *y, u32 rows, u32 nb,
                        const G float *bias, const G float *res, u32 T, u32 xs, u32 ys, u32 rs) {
  const u32 n_tx = (T + QF_TP - 1u) / QF_TP;
  const u32 n_ry = (rows + 127u) / 128u;
  u32 tx = wgid(), ry = tokid();
  if (n_ry <= 8u && n_tx >= 4u) {
    const u32 lin = ry * n_tx + tx;
    ry = lin % n_ry;
    tx = lin / n_ry;
  }
  const u32 p0 = tx * QF_TP, rb = ry * 128u;
  if (p0 >= T || rb >= rows) return;
  const u32 npp = T - p0 < QF_TP ? T - p0 : QF_TP;
  const u32 t0 = tid(), w = t0 >> 5, l = lane(), h = l >> 4, c = l & 15u;
  const u32 rw = rb + w * 16u;
  const u32 r = rw + c, rr = r < rows ? r : rows - 1u;
  const G u8 *wrow = (const G u8 *)qw + (unsigned long)rr * nb * 32u;
  const G f16 *srow = qs + (unsigned long)rr * nb;

  const u32 pj = t0 >> 2, bk = (t0 >> 1) & 1u, hf = t0 & 1u;
  const u32 pv = p0 + (pj < npp ? pj : 0u);
  const G u8 *xp = xq + (unsigned long)pv * xs + bk * 32u + hf * 16u;
  const G float *xd = (const G float *)(xq + (unsigned long)pv * xs + 32u * nb) + bk;

  u32x4 rq;
  float rd;
#define QF_FETCH(kb0_)                                                                           \
  do {                                                                                           \
    rq = *(const G u32x4 *)(xp + ((kb0_) << 5));                                                 \
    rd = xd[(kb0_)];                                                                             \
  } while (0)
#define QF_STORE(bf_)                                                                            \
  do {                                                                                           \
    *(LDSP qf_h16 *)&qf_x[bf_][pj][bk * 32u + hf * 16u] = qf_i8x16_to_h16(rq, qf_scale128(rd));  \
  } while (0)

  f8 acc[QF_TT];
#pragma unroll
  for (u32 j = 0u; j < QF_TT; j++) acc[j] = (f8)(0.0f);

  QF_FETCH(0u);
  QF_STORE(0u);
  lbarrier();

  u32x4 wq[4];
  qf_h2 ws;
  {
    const G u32x4 *p = (const G u32x4 *)wrow;
    wq[0] = p[0]; wq[1] = p[1]; wq[2] = p[2]; wq[3] = p[3];
    ws = *(const G qf_h2 *)srow;
  }

  u32 bf = 0u;
  for (u32 kb0 = 0u; kb0 < nb; kb0 += QF_KB) {
    const int more = kb0 + QF_KB < nb;
    const u32 kb_next = more ? (kb0 + QF_KB) : kb0;
    const u32 w_off = more ? (QF_KB << 5) : 0u;
    const u32 s_off = more ? QF_KB : 0u;
    QF_FETCH(kb_next);
    if (rw < rows) {
      const qf_h2 wsc = ws * (qf_h2){(f16)128.0f, (f16)128.0f};
      ws = *(const G qf_h2 *)(srow + s_off);
      const G u32x4 *pn = (const G u32x4 *)(wrow + w_off);
      const u32x4 wn0 = pn[0], wn1 = pn[1], wn2 = pn[2], wn3 = pn[3];
#pragma unroll
      for (u32 k = 0u; k < QF_KB; k++) {
        const f16 wdk = k == 0u ? wsc.x : wsc.y;
#pragma unroll
        for (u32 kh = 0u; kh < 2u; kh++) {
          const qf_h16 bw = qf_i8x16_to_h16(wq[2u * k + kh], wdk);
#pragma unroll
          for (u32 j = 0u; j < QF_TT; j++) {
            const qf_h16 ax = *(const LDSP qf_h16 *)&qf_x[bf][16u * j + c][k * 32u + kh * 16u];
            acc[j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ax, bw, acc[j]);
            __asm__ volatile("" : "+v"(acc[j]));
          }
        }
      }
      wq[0] = wn0; wq[1] = wn1; wq[2] = wn2; wq[3] = wn3;
      wrow += QF_KB * 32u;
      srow += QF_KB;
    }
    if (more) QF_STORE(bf ^ 1u);
    lbarrier();
    bf ^= 1u;
  }
#undef QF_FETCH
#undef QF_STORE

  const float bv = (bias && r < rows) ? bias[r] : 0.0f;
#pragma unroll
  for (u32 j = 0u; j < QF_TT; j++) {
    if (16u * j >= npp) break;
#pragma clang loop unroll(disable)
    for (u32 v = 0u; v < 8u; v++) {
      const u32 pj_o = 16u * j + 2u * v + h;
      if (pj_o >= npp) continue;
      const u32 pid = p0 + pj_o;
      const G float *rr = res ? res + (unsigned long)pid * rs : 0;
      if (r < rows) {
        float val = acc[j][v] + bv;
        if (rr) val += rr[r];
        y[(unsigned long)pid * ys + r] = val;
      }
    }
  }
}

/* 2. Dense 128x128 Q8_0 -> FP16 WMMA (KB=1 -> 20,480 B LDS = 3 WGs/CU, 117 VGPRs = 12w, 8 token tiles/W!) */
#define QF8_TP 128u
#define QF8_STR 40u
static LDS f16 qf8_x[2][QF8_TP][QF8_STR] __attribute__((aligned(16))); /* 20,480 B */

KERNEL ie_gemm_q8w_f16m128(const G u32 *qw, const G f16 *qs, const G u8 *xq, G float *y, u32 rows, u32 nb,
                           const G float *bias, const G float *res, u32 T, u32 xs, u32 ys, u32 rs) {
  const u32 n_tx = (T + QF8_TP - 1u) / QF8_TP;
  const u32 n_ry = (rows + 127u) / 128u;
  u32 tx = wgid(), ry = tokid();
  if (n_ry <= 8u && n_tx >= 4u) {
    const u32 lin = ry * n_tx + tx;
    ry = lin % n_ry;
    tx = lin / n_ry;
  }
  const u32 p0 = tx * QF8_TP, rb = ry * 128u;
  if (p0 >= T || rb >= rows) return;
  const u32 npp = T - p0 < QF8_TP ? T - p0 : QF8_TP;
  const u32 t0 = tid(), w = t0 >> 5, l = lane(), h = l >> 4, c = l & 15u;
  const u32 rw = rb + w * 16u;
  const u32 r = rw + c, rr = r < rows ? r : rows - 1u;
  const G u8 *wrow = (const G u8 *)qw + (unsigned long)rr * nb * 32u;
  const G f16 *srow = qs + (unsigned long)rr * nb;

  const u32 pj = t0 >> 1, hf = t0 & 1u;
  const u32 pv = p0 + (pj < npp ? pj : 0u);
  const G u8 *xp = xq + (unsigned long)pv * xs + hf * 16u;
  const G float *xd = (const G float *)(xq + (unsigned long)pv * xs + 32u * nb);

  u32x4 rq;
  float rd;
#define QF8_FETCH(kb0_)                                                                          \
  do {                                                                                           \
    rq = *(const G u32x4 *)(xp + ((kb0_) << 5));                                                 \
    rd = xd[(kb0_)];                                                                             \
  } while (0)
#define QF8_STORE(bf_)                                                                           \
  do {                                                                                           \
    *(LDSP qf_h16 *)&qf8_x[bf_][pj][hf * 16u] = qf_i8x16_to_h16(rq, qf_scale128(rd));            \
  } while (0)

  f8 acc[8];
#pragma unroll
  for (u32 j = 0u; j < 8u; j++) acc[j] = (f8)(0.0f);

  QF8_FETCH(0u);
  QF8_STORE(0u);
  lbarrier();

  u32x4 wq0 = ((const G u32x4 *)wrow)[0], wq1 = ((const G u32x4 *)wrow)[1];
  f16 ws = srow[0];

  u32 bf = 0u;
  for (u32 kb0 = 0u; kb0 < nb; kb0++) {
    const int more = kb0 + 1u < nb;
    const u32 kb_next = more ? (kb0 + 1u) : kb0;
    const u32 w_off = more ? 32u : 0u;
    const u32 s_off = more ? 1u : 0u;
    QF8_FETCH(kb_next);
    if (rw < rows) {
      const f16 wdk = ws * (f16)128.0f;
      ws = srow[s_off];
      const G u32x4 *pn = (const G u32x4 *)(wrow + w_off);
      const u32x4 wn0 = pn[0], wn1 = pn[1];
      {
        const qf_h16 bw0 = qf_i8x16_to_h16(wq0, wdk);
#pragma unroll
        for (u32 j = 0u; j < 8u; j++) {
          const qf_h16 ax = *(const LDSP qf_h16 *)&qf8_x[bf][16u * j + c][0u];
          acc[j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ax, bw0, acc[j]);
          __asm__ volatile("" : "+v"(acc[j]));
        }
      }
      {
        const qf_h16 bw1 = qf_i8x16_to_h16(wq1, wdk);
#pragma unroll
        for (u32 j = 0u; j < 8u; j++) {
          const qf_h16 ax = *(const LDSP qf_h16 *)&qf8_x[bf][16u * j + c][16u];
          acc[j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ax, bw1, acc[j]);
          __asm__ volatile("" : "+v"(acc[j]));
        }
      }
      wq0 = wn0; wq1 = wn1;
      wrow += 32u;
      srow += 1u;
    }
    if (more) QF8_STORE(bf ^ 1u);
    lbarrier();
    bf ^= 1u;
  }
#undef QF8_FETCH
#undef QF8_STORE

  const float bv = (bias && r < rows) ? bias[r] : 0.0f;
#pragma unroll
  for (u32 j = 0u; j < 8u; j++) {
    if (16u * j >= npp) break;
#pragma clang loop unroll(disable)
    for (u32 v = 0u; v < 8u; v++) {
      const u32 pj_o = 16u * j + 2u * v + h;
      if (pj_o >= npp) continue;
      const u32 pid = p0 + pj_o;
      const G float *rr = res ? res + (unsigned long)pid * rs : 0;
      if (r < rows) {
        float val = acc[j][v] + bv;
        if (rr) val += rr[r];
        y[(unsigned long)pid * ys + r] = val;
      }
    }
  }
}

/* 3. MoE gate/up + SwiGLU + Q8_0 using Q8_0 -> FP16 WMMA (TP=32, KB=4, NS=x8_split balanced!
 * LDS: union(x[2][32][136] = 17,408 B, y[32][128] = 16,384 B) = 17,408 B = 3 WGs/CU, 97 VGPRs = 12w!) */
#define QFG_TP 32u
#define QFG_KB 4u
#define QFG_STR 136u
static LDS union {
  f16 x[2][QFG_TP][QFG_STR]; /* 17,408 B */
  float y[32u][128u];        /* 16,384 B */
} qfg_lds __attribute__((aligned(16)));

KERNEL ie_gemm_x8_gul_f16m(const G u32 *qw0, const G u16 *qs0, const G u8 *X, G u8 *MQ, u32 eff, u32 nb,
                           const G u32 *list, const G u32 *offs, u32 ns_in, u32 qwn, u32 qsn, u32 xs, u32 qstr,
                           u32 xdiv, u32 kind) {
  const u32 ns = ns_in ? ns_in : 1u, e = tokid() / ns, q = tokid() % ns;
  const u32 p0 = offs[e] + q * QFG_TP, p1 = offs[e + 1u];
  const u32 rb = wgid() * 64u;
  if (p0 >= p1 || rb >= eff) return;
  const u32 t0 = tid(), w = t0 >> 5, l = lane(), h = l >> 4, c = l & 15u;
  const u32 rw = (w >= 4u ? eff : 0u) + rb + (w & 3u) * 16u;
  const u32 tiled = kind == IE_KIND_Q8T;
  const u32 wst = tiled ? 512u : 32u, sst = tiled ? 16u : 1u;
  const G u8 *qw = (const G u8 *)(qw0 + (unsigned long)e * qwn);
  const G f16 *qs = (const G f16 *)(qs0 + (unsigned long)e * qsn);
  const u32 rr = rw + c;
  const unsigned long bi = tiled ? (unsigned long)(rr >> 4) * nb * 16u + (rr & 15u) : (unsigned long)rr * nb;
  const G u8 *wrow = qw + bi * 32u;
  const G f16 *srow = qs + bi;

  for (u32 pb = p0; pb < p1; pb += QFG_TP * ns) {
    if (pb > p0) lbarrier();
    const u32 npp = p1 - pb < QFG_TP ? p1 - pb : QFG_TP;
    const u32 pj = t0 >> 3, bk = (t0 >> 1) & 3u, hf = t0 & 1u;
    const u32 pid_x = list[pb + (pj < npp ? pj : 0u)];
    const G u8 *xp = X + (unsigned long)(pid_x / xdiv) * xs + bk * 32u + hf * 16u;
    const G float *xd = (const G float *)(X + (unsigned long)(pid_x / xdiv) * xs + 32u * nb) + bk;

    u32x4 rq;
    float rd;
#define QFG_FETCH(kb0_)                                                                          \
  do {                                                                                           \
    rq = *(const G u32x4 *)(xp + ((kb0_) << 5));                                                 \
    rd = xd[(kb0_)];                                                                             \
  } while (0)
#define QFG_STORE(bf_)                                                                           \
  do {                                                                                           \
    *(LDSP qf_h16 *)&qfg_lds.x[bf_][pj][bk * 32u + hf * 16u] = qf_i8x16_to_h16(rq, qf_scale128(rd)); \
  } while (0)

    f8 acc0 = (f8)(0.0f), acc1 = (f8)(0.0f);
    QFG_FETCH(0u);
    QFG_STORE(0u);
    lbarrier();

    u32x4 w0[2], w1[2];
    f16 wd[2];
    {
      const G u32x4 *p = (const G u32x4 *)wrow;
      w0[0] = p[0]; w1[0] = p[1];
      wd[0] = srow[0];
    }

    u32 bf = 0u;
    for (u32 kb0 = 0u; kb0 < nb; kb0 += QFG_KB) {
      const int more = kb0 + QFG_KB < nb;
      const u32 kb_next = more ? (kb0 + QFG_KB) : kb0;
      const u32 w_next = more ? (QFG_KB * wst) : 0u;
      const u32 s_next = more ? (QFG_KB * sst) : 0u;
      QFG_FETCH(kb_next);
#pragma unroll
      for (u32 k = 0u; k < QFG_KB; k++) {
        const u32 sc = k & 1u, sn = sc ^ 1u;
        const u32 w_off = (k + 1u < QFG_KB) ? ((k + 1u) * wst) : w_next;
        const u32 s_off = (k + 1u < QFG_KB) ? ((k + 1u) * sst) : s_next;
        const G u32x4 *p = (const G u32x4 *)(wrow + w_off);
        w0[sn] = p[0]; w1[sn] = p[1];
        wd[sn] = srow[s_off];
        const f16 wdk = wd[sc] * (f16)128.0f;
        {
          const qf_h16 bw0 = qf_i8x16_to_h16(w0[sc], wdk);
          const qf_h16 ax0 = *(const LDSP qf_h16 *)&qfg_lds.x[bf][c][k * 32u];
          const qf_h16 ax1 = *(const LDSP qf_h16 *)&qfg_lds.x[bf][16u + c][k * 32u];
          acc0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ax0, bw0, acc0);
          __asm__ volatile("" : "+v"(acc0));
          acc1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ax1, bw0, acc1);
          __asm__ volatile("" : "+v"(acc1));
        }
        {
          const qf_h16 bw1 = qf_i8x16_to_h16(w1[sc], wdk);
          const qf_h16 ax0 = *(const LDSP qf_h16 *)&qfg_lds.x[bf][c][k * 32u + 16u];
          const qf_h16 ax1 = *(const LDSP qf_h16 *)&qfg_lds.x[bf][16u + c][k * 32u + 16u];
          acc0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ax0, bw1, acc0);
          __asm__ volatile("" : "+v"(acc0));
          acc1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ax1, bw1, acc1);
          __asm__ volatile("" : "+v"(acc1));
        }
      }
      wrow += QFG_KB * wst;
      srow += QFG_KB * sst;
      if (more) QFG_STORE(bf ^ 1u);
      lbarrier();
      bf ^= 1u;
    }
    wrow -= (unsigned long)nb * wst;
    srow -= (unsigned long)nb * sst;
#undef QFG_FETCH
#undef QFG_STORE

#pragma unroll
    for (u32 v = 0u; v < 8u; v++) {
      const u32 p0j = 2u * v + h, p1j = 16u + p0j;
      if (p0j < npp) qfg_lds.y[p0j][16u * w + c] = acc0[v];
      if (p1j < npp) qfg_lds.y[p1j][16u * w + c] = acc1[v];
    }
    lbarrier();
    const u32 blk = w & 1u, wtok = w >> 1, b_idx = (rb >> 5) + blk, nb_eff = eff >> 5;
    for (u32 pj_o = wtok; pj_o < npp; pj_o += 4u) {
      const u32 pid = list[pb + pj_o];
      const float g = qfg_lds.y[pj_o][32u * blk + l];
      const float u = qfg_lds.y[pj_o][64u + 32u * blk + l];
      const float v = g / (1.0f + __builtin_expf(-g)) * u;
      quant_wave(v, b_idx, MQ + (unsigned long)pid * qstr, nb_eff);
    }
  }
}

/* 4. MoE down-proj clamped-FP16 using Q8_0 -> FP16 WMMA (TP=64, KB=2 -> 18,432 B LDS = 3 WGs/CU, 101v = 12w) */
KERNEL ie_gemm_x8_f16w_f16m(const G u32 *qw0, const G u16 *qs0, const G u8 *X, G u8 *Y, u32 rows, u32 nb,
                            const G u32 *list, const G u32 *offs, u32 np, u32 qwn, u32 qsn, u32 xs, u32 ys,
                            u32 xdiv, u32 kind, const G u8 *res, u32 rs) {
  (void)res; (void)rs;
  const u32 ns = list && np ? np : 1u, e = list ? tokid() / ns : 0u, q = list ? tokid() % ns : 0u;
  const u32 p0 = (list ? offs[e] : 0u) + q * QF_TP, p1 = list ? offs[e + 1u] : np;
  const u32 rb = wgid() * 128u;
  if (p0 >= p1 || rb >= rows) return;
  const u32 t0 = tid(), w = t0 >> 5, l = lane(), h = l >> 4, c = l & 15u;
  const u32 rw = rb + w * 16u;
  const u32 tiled = kind == IE_KIND_Q8T;
  const u32 wst = tiled ? 512u : 32u, sst = tiled ? 16u : 1u;
  const G u8 *qw = (const G u8 *)(qw0 + (unsigned long)e * qwn);
  const G f16 *qs = (const G f16 *)(qs0 + (unsigned long)e * qsn);
  const u32 rr = rw + c < rows ? rw + c : rows - 1u;
  const unsigned long bi = tiled ? (unsigned long)(rr >> 4) * nb * 16u + (rr & 15u) : (unsigned long)rr * nb;
  const G u8 *wrow = qw + bi * 32u;
  const G f16 *srow = qs + bi;

  for (u32 pb = p0; pb < p1; pb += QF_TP * ns) {
    const u32 npp = p1 - pb < QF_TP ? p1 - pb : QF_TP;
    const u32 pj = t0 >> 2, bk = (t0 >> 1) & 1u, hf = t0 & 1u;
    const u32 pid_x = list ? list[pb + (pj < npp ? pj : 0u)] : pb + (pj < npp ? pj : 0u);
    const G u8 *xp = X + (unsigned long)(pid_x / xdiv) * xs + bk * 32u + hf * 16u;
    const G float *xd = (const G float *)(X + (unsigned long)(pid_x / xdiv) * xs + 32u * nb) + bk;

    u32x4 rq;
    float rd;
#define QFD_FETCH(kb0_)                                                                          \
  do {                                                                                           \
    rq = *(const G u32x4 *)(xp + ((kb0_) << 5));                                                 \
    rd = xd[(kb0_)];                                                                             \
  } while (0)
#define QFD_STORE(bf_)                                                                           \
  do {                                                                                           \
    *(LDSP qf_h16 *)&qf_x[bf_][pj][bk * 32u + hf * 16u] = qf_i8x16_to_h16(rq, qf_scale128(rd));  \
  } while (0)

    f8 acc[QF_TT];
#pragma unroll
    for (u32 j = 0u; j < QF_TT; j++) acc[j] = (f8)(0.0f);

    QFD_FETCH(0u);
    QFD_STORE(0u);
    lbarrier();

    u32x4 w0[2], w1[2];
    f16 wd[2];
    {
      const G u32x4 *p = (const G u32x4 *)wrow;
      w0[0] = p[0]; w1[0] = p[1];
      wd[0] = srow[0];
    }

    u32 bf = 0u;
    for (u32 kb0 = 0u; kb0 < nb; kb0 += QF_KB) {
      const int more = kb0 + QF_KB < nb;
      const u32 kb_next = more ? (kb0 + QF_KB) : kb0;
      const u32 w_next = more ? (QF_KB * wst) : 0u;
      const u32 s_next = more ? (QF_KB * sst) : 0u;
      QFD_FETCH(kb_next);
      if (rw < rows) {
#pragma unroll
        for (u32 k = 0u; k < QF_KB; k++) {
          const u32 sc = k & 1u, sn = sc ^ 1u;
          const u32 w_off = (k + 1u < QF_KB) ? ((k + 1u) * wst) : w_next;
          const u32 s_off = (k + 1u < QF_KB) ? ((k + 1u) * sst) : s_next;
          const G u32x4 *p = (const G u32x4 *)(wrow + w_off);
          w0[sn] = p[0]; w1[sn] = p[1];
          wd[sn] = srow[s_off];
          const f16 wdk = wd[sc] * (f16)128.0f;
          {
            const qf_h16 bw0 = qf_i8x16_to_h16(w0[sc], wdk);
#pragma unroll
            for (u32 j = 0u; j < QF_TT; j++) {
              const qf_h16 ax = *(const LDSP qf_h16 *)&qf_x[bf][16u * j + c][k * 32u];
              acc[j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ax, bw0, acc[j]);
              __asm__ volatile("" : "+v"(acc[j]));
            }
          }
          {
            const qf_h16 bw1 = qf_i8x16_to_h16(w1[sc], wdk);
#pragma unroll
            for (u32 j = 0u; j < QF_TT; j++) {
              const qf_h16 ax = *(const LDSP qf_h16 *)&qf_x[bf][16u * j + c][k * 32u + 16u];
              acc[j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ax, bw1, acc[j]);
              __asm__ volatile("" : "+v"(acc[j]));
            }
          }
        }
        wrow += QF_KB * wst;
        srow += QF_KB * sst;
      }
      if (more) QFD_STORE(bf ^ 1u);
      lbarrier();
      bf ^= 1u;
    }
    if (rw < rows) {
      wrow -= (unsigned long)nb * wst;
      srow -= (unsigned long)nb * sst;
    }
#undef QFD_FETCH
#undef QFD_STORE

    const u32 r_out = rw + c;
#pragma unroll
    for (u32 j = 0u; j < QF_TT; j++) {
      if (16u * j >= npp) break;
#pragma clang loop unroll(disable)
      for (u32 v = 0u; v < 8u; v++) {
        const u32 pj_o = 16u * j + 2u * v + h;
        if (pj_o >= npp) continue;
        const u32 pid = list ? list[pb + pj_o] : pb + pj_o;
        if (r_out < rows) {
          float val = __builtin_fminf(__builtin_fmaxf(acc[j][v], -65504.0f), 65504.0f);
          ((G f16 *)(Y + (unsigned long)pid * ys))[r_out] = (f16)val;
        }
      }
    }
  }
}
#endif
#if defined(__GFX11__) && !defined(X8_SFX)
/* === Patch 10A: ie_gemm_q8w_128x64_v3 / _nt (100% bitwise exact Q8_0, VOPD dual-issue, 2D L2 swizzle, 128B NT Y) === */
static LDS union {
  struct {
    u8 q[2][Q6_TP * Q6_QS];      /* 18,432 B */
    float d[2][Q6_KB * Q6_TP];   /*  2,048 B -> 20,480 B */
  } s;
  float y[32u][128u];            /* 16,384 B (unioned -> 0 extra LDS!) */
} q10_lds __attribute__((aligned(16)));

static inline __attribute__((always_inline)) void q10_dense_body(
    const G u32 *qw, const G f16 *qs, const G u8 *xq, G float *y, u32 rows, u32 nb,
    const G float *bias, const G float *res, u32 T, u32 xs, u32 ys, u32 rs, const int nt_y) {
  const u32 n_tx = (T + Q6_TP - 1u) / Q6_TP;
  const u32 n_ry = (rows + 127u) / 128u;
  u32 tx = wgid(), ry = tokid();
  /* 2D L2/MALL swizzle: keep G row-tiles of W + ~15 token-tiles of X co-resident in 4 MB L2 */
  if (n_ry > 1u && n_tx >= 4u) {
    const u32 lin = ry * n_tx + tx;
    const u32 g_band = (nb <= 64u) ? 8u : 4u;
    const u32 blk = g_band * n_tx;
    const u32 b_id = lin / blk;
    const u32 rem = lin - b_id * blk;
    const u32 ry0 = b_id * g_band;
    const u32 g_sz = n_ry - ry0 < g_band ? n_ry - ry0 : g_band;
    ry = ry0 + (rem % g_sz);
    tx = rem / g_sz;
  }
  const u32 p0 = tx * Q6_TP, rb = ry * 128u;
  if (p0 >= T || rb >= rows) return;
  const u32 npp = T - p0 < Q6_TP ? T - p0 : Q6_TP;
  const u32 t0 = tid(), w = t0 >> 5, l = lane(), h = l >> 4, c = l & 15u;
  const u32 rw = rb + w * 16u;
  const u32 r_my = rw + c, rr = r_my < rows ? r_my : rows - 1u;
  const G u8 *wrow = (const G u8 *)qw + (unsigned long)rr * nb * 32u;
  const G f16 *srow = qs + (unsigned long)rr * nb;

  const G u8 *xp[Q6_NQ];
  u32 lq[Q6_NQ];
#pragma unroll
  for (u32 s = 0; s < Q6_NQ; s++) {
    const u32 i = t0 + NT * s, pj = i >> 3, o = i & 7u;
    xp[s] = xq + (unsigned long)(p0 + (pj < npp ? pj : 0u)) * xs + o * 16u;
    lq[s] = pj * Q6_QS + o * 16u;
  }
  const u32 dk = t0 >> 6, dj = t0 & 63u, dm = dj & 15u;
  const u32 ld = dk * Q6_TP + (dj & ~15u) + (dm & 1u) * 8u + (dm >> 1);
  const G float *xd = (const G float *)(xq + (unsigned long)(p0 + (dj < npp ? dj : 0u)) * xs + 32u * nb) + dk;

  u32x4 rq[Q6_NQ];
  float rd;
#define Q10_FETCH(kb0_)                                                                          \
  do {                                                                                           \
    _Pragma("unroll") for (u32 s = 0; s < Q6_NQ; s++)                                            \
        rq[s] = *(const G u32x4 *)(xp[s] + ((kb0_) << 5));                                       \
    rd = xd[(kb0_)];                                                                             \
  } while (0)
#define Q10_STORE(bf_)                                                                           \
  do {                                                                                           \
    _Pragma("unroll") for (u32 s = 0; s < Q6_NQ; s++)                                            \
        *(LDSP u32x4 *)(q10_lds.s.q[bf_] + lq[s]) = rq[s];                                       \
    q10_lds.s.d[bf_][ld] = rd;                                                                   \
  } while (0)

  v8i x8z = (v8i)(0);
  __asm__ volatile("" : "+v"(x8z));
  float acc[Q6_TT][8];
#pragma unroll
  for (u32 j = 0; j < Q6_TT; j++)
#pragma unroll
    for (u32 v = 0; v < 8u; v++) acc[j][v] = 0.0f;

  Q10_FETCH(0u);
  Q10_STORE(0u);
  lbarrier();

  x8_v4i w0[2], w1[2];
  q6_h4 sh;
  {
    const G u32x4 *p = (const G u32x4 *)wrow;
    w0[0] = __builtin_bit_cast(x8_v4i, p[0]);
    w1[0] = __builtin_bit_cast(x8_v4i, p[1]);
    sh = *(const G q6_h4 *)srow;
  }

  u32 bf = 0u;
  for (u32 kb0 = 0u; kb0 < nb; kb0 += Q6_KB) {
    const int more = kb0 + Q6_KB < nb;
    const u32 s_next = more ? Q6_KB : 0u;
    const u32 w_next = more ? (Q6_KB << 5) : 0u;
    if (more) Q10_FETCH(kb0 + Q6_KB);
    if (rw < rows) {
      float wd0 = (float)sh[0], wd1 = (float)sh[1], wd2 = (float)sh[2], wd3 = (float)sh[3];
      __asm__ volatile("" : "+v"(wd0), "+v"(wd1), "+v"(wd2), "+v"(wd3));
      const float wda[4] = {wd0, wd1, wd2, wd3};
      sh = *(const G q6_h4 *)(srow + s_next);
#pragma unroll
      for (u32 k = 0; k < Q6_KB; k++) {
        const u32 sc = k & 1u, sn = sc ^ 1u;
        const u32 w_off = (k + 1u < Q6_KB) ? ((k + 1u) << 5) : w_next;
        const G u32x4 *p = (const G u32x4 *)(wrow + w_off);
        w0[sn] = __builtin_bit_cast(x8_v4i, p[0]);
        w1[sn] = __builtin_bit_cast(x8_v4i, p[1]);
        const float wdk0 = wda[k];
        float wdk1 = wdk0;
        __asm__ volatile("" : "+v"(wdk1));
#pragma unroll
        for (u32 j = 0; j < Q6_TT; j++) {
          const LDSP u8 *ap = q10_lds.s.q[bf] + (16u * j + c) * Q6_QS + (k << 5);
          const x8_v4i a0 = *(const LDSP x8_v4i *)ap, a1 = *(const LDSP x8_v4i *)(ap + 16u);
          const LDSP f32x4 *dp = (const LDSP f32x4 *)(q10_lds.s.d[bf] + k * Q6_TP + 16u * j + 8u * h);
          const f32x4 d0 = dp[0], d1 = dp[1];
          v8i cc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0, true, w0[sc], x8z, false);
          cc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1, true, w1[sc], cc, false);
          const float s0 = wdk0 * d0.x, s1 = wdk1 * d0.y, s2 = wdk0 * d0.z, s3 = wdk1 * d0.w;
          const float s4 = wdk0 * d1.x, s5 = wdk1 * d1.y, s6 = wdk0 * d1.z, s7 = wdk1 * d1.w;
          const float c0 = (float)cc[0], c1 = (float)cc[1], c2 = (float)cc[2], c3 = (float)cc[3];
          const float c4 = (float)cc[4], c5 = (float)cc[5], c6 = (float)cc[6], c7 = (float)cc[7];
          acc[j][0] += s0 * c0;
          acc[j][1] += s1 * c1;
          acc[j][2] += s2 * c2;
          acc[j][3] += s3 * c3;
          acc[j][4] += s4 * c4;
          acc[j][5] += s5 * c5;
          acc[j][6] += s6 * c6;
          acc[j][7] += s7 * c7;
        }
      }
      wrow += Q6_KB * 32u;
      srow += Q6_KB;
    }
    if (more) Q10_STORE(bf ^ 1u);
    lbarrier();
    bf ^= 1u;
  }
#undef Q10_FETCH
#undef Q10_STORE

  /* Epilogue: LDS-coalesced 128-byte aligned full-cache-line store (compile-time nt_y guarantees slc dlc!) */
  const float bv = (bias && r_my < rows) ? bias[r_my] : 0.0f;
  const u32 col_w = (w & 3u) * 32u + l;
  const u32 r_out = rb + col_w;
  const u32 half_w = w >> 2;

  const u32 n0 = npp < 32u ? npp : 32u;
#pragma unroll
  for (u32 j = 0; j < 2u; j++)
#pragma unroll
    for (u32 v = 0; v < 8u; v++) {
      const u32 pj = 16u * j + 2u * v + h;
      if (pj < n0) q10_lds.y[pj][16u * w + c] = acc[j][v] + bv;
    }
  lbarrier();
  if (r_out < rows) {
    for (u32 pj = half_w; pj < n0; pj += 2u) {
      const u32 pid = p0 + pj;
      float val = q10_lds.y[pj][col_w];
      if (!nt_y && res) val += res[(unsigned long)pid * rs + r_out];
      G float *dst = y + (unsigned long)pid * ys + r_out;
      if (nt_y) __builtin_nontemporal_store(val, dst);
      else *dst = val;
    }
  }

  if (npp > 32u) {
    lbarrier();
    const u32 n1 = npp - 32u;
#pragma unroll
    for (u32 j = 0; j < 2u; j++)
#pragma unroll
      for (u32 v = 0; v < 8u; v++) {
        const u32 pj = 16u * j + 2u * v + h;
        if (pj < n1) q10_lds.y[pj][16u * w + c] = acc[2u + j][v] + bv;
      }
    lbarrier();
    if (r_out < rows) {
      for (u32 pj = half_w; pj < n1; pj += 2u) {
        const u32 pid = p0 + 32u + pj;
        float val = q10_lds.y[pj][col_w];
        if (!nt_y && res) val += res[(unsigned long)pid * rs + r_out];
        G float *dst = y + (unsigned long)pid * ys + r_out;
        if (nt_y) __builtin_nontemporal_store(val, dst);
        else *dst = val;
      }
    }
  }
}

KERNEL ie_gemm_q8w_128x64_v3(const G u32 *qw, const G f16 *qs, const G u8 *xq, G float *y, u32 rows, u32 nb,
                             const G float *bias, const G float *res, u32 T, u32 xs, u32 ys, u32 rs) {
  q10_dense_body(qw, qs, xq, y, rows, nb, bias, res, T, xs, ys, rs, 0);
}

KERNEL ie_gemm_q8w_128x64_v3_nt(const G u32 *qw, const G f16 *qs, const G u8 *xq, G float *y, u32 rows, u32 nb,
                                const G float *bias, const G float *res, u32 T, u32 xs, u32 ys, u32 rs) {
  q10_dense_body(qw, qs, xq, y, rows, nb, bias, res, T, xs, ys, rs, 1);
}

/* === Patch 10B: ie_gemm_x8_gul_v2 (TP=32 KB=4 branchless, 117v/12w = +50% occupancy, VOPD, 23-bit silu) === */
#define G10_KB 4u
#define G10_TT 2u
#define G10_TP 32u
#define G10_QS (G10_KB * 32u + 16u) /* 144 B/pair */
static LDS union {
  struct {
    u8 q[2][G10_TP * G10_QS];    /* 9,216 B */
    float d[2][G10_KB * G10_TP]; /* 1,024 B -> 10,240 B */
  } s;
  float y[32u][128u];            /* 16,384 B */
} g10_lds __attribute__((aligned(16)));

KERNEL ie_gemm_x8_gul_v2(const G u32 *qw0, const G u16 *qs0, const G u8 *X, G u8 *MQ, u32 eff, u32 nb,
                         const G u32 *list, const G u32 *offs, u32 ns_in, u32 qwn, u32 qsn, u32 xs, u32 qstr,
                         u32 xdiv, u32 kind) {
  const u32 ns = ns_in ? ns_in : 1u, e = tokid() / ns, q = tokid() % ns;
  const u32 p0 = offs[e] + q * G10_TP, p1 = offs[e + 1u];
  const u32 rb = wgid() * 64u;
  if (p0 >= p1 || rb >= eff) return;
  const u32 t0 = tid(), w = t0 >> 5, l = lane(), h = l >> 4, c = l & 15u;
  const u32 rw = (w >= 4u ? eff : 0u) + rb + (w & 3u) * 16u;
  const u32 tiled = kind == IE_KIND_Q8T;
  const u32 wst = tiled ? 512u : 32u, sst = tiled ? 16u : 1u;
  const G u8 *qw = (const G u8 *)(qw0 + (unsigned long)e * qwn);
  const G f16 *qs = (const G f16 *)(qs0 + (unsigned long)e * qsn);
  const u32 rr = rw + c;
  const unsigned long bi = tiled ? (unsigned long)(rr >> 4) * nb * 16u + (rr & 15u) : (unsigned long)rr * nb;
  const G u8 *wrow = qw + bi * 32u;
  const G f16 *srow = qs + bi;

  v8i x8z = (v8i)(0);
  __asm__ volatile("" : "+v"(x8z));

  for (u32 pb = p0; pb < p1; pb += G10_TP * ns) {
    if (pb > p0) lbarrier();
    const u32 npp = p1 - pb < G10_TP ? p1 - pb : G10_TP;
    const u32 pj_q = t0 >> 3, o_q = t0 & 7u;
    const u32 pid_q = list[pb + (pj_q < npp ? pj_q : 0u)];
    const G u8 *xp = X + (unsigned long)(pid_q / xdiv) * xs + o_q * 16u;
    const u32 lq = pj_q * G10_QS + o_q * 16u;

    const u32 dk = t0 >> 5, dj = t0 & 31u, dm = dj & 15u;
    const u32 has_d = t0 < G10_KB * G10_TP;
    const u32 ld = dk * G10_TP + (dj & ~15u) + (dm & 1u) * 8u + (dm >> 1);
    const u32 pid_d = list[pb + (dj < npp ? dj : 0u)];
    const G float *xd = (const G float *)(X + (unsigned long)(pid_d / xdiv) * xs + 32u * nb) + dk;

    u32x4 rq;
    float rd = 0.0f;
#define G10_FETCH(kb0_)                                               \
  do {                                                                \
    rq = *(const G u32x4 *)(xp + ((kb0_) << 5));                      \
    if (has_d) rd = xd[(kb0_)];                                       \
  } while (0)
#define G10_STORE(bf_)                                                \
  do {                                                                \
    *(LDSP u32x4 *)(g10_lds.s.q[bf_] + lq) = rq;                      \
    if (has_d) g10_lds.s.d[bf_][ld] = rd;                             \
  } while (0)

    float acc[G10_TT][8];
#pragma unroll
    for (u32 j = 0; j < G10_TT; j++)
#pragma unroll
      for (u32 v = 0; v < 8u; v++) acc[j][v] = 0.0f;
    G10_FETCH(0u);
    G10_STORE(0u);
    lbarrier();

    x8_v4i w0c, w1c;
    float wdc;
    {
      const G u32x4 *p = (const G u32x4 *)wrow;
      w0c = __builtin_bit_cast(x8_v4i, p[0]);
      w1c = __builtin_bit_cast(x8_v4i, p[1]);
      wdc = (float)srow[0];
    }

    u32 bf = 0u;
    for (u32 kb0 = 0u; kb0 < nb; kb0 += G10_KB) {
      const int more = kb0 + G10_KB < nb;
      const u32 w_next = more ? (G10_KB * wst) : 0u;
      const u32 s_next = more ? (G10_KB * sst) : 0u;
      if (more) G10_FETCH(kb0 + G10_KB);
#pragma clang loop unroll(disable)
      for (u32 k = 0; k < G10_KB; k++) {
        const u32 w_off = (k + 1u < G10_KB) ? ((k + 1u) * wst) : w_next;
        const u32 s_off = (k + 1u < G10_KB) ? ((k + 1u) * sst) : s_next;
        const G u32x4 *p = (const G u32x4 *)(wrow + w_off);
        const x8_v4i w0n = __builtin_bit_cast(x8_v4i, p[0]);
        const x8_v4i w1n = __builtin_bit_cast(x8_v4i, p[1]);
        const float wdn = (float)srow[s_off];
        float wdk0 = wdc, wdk1 = wdc;
        __asm__ volatile("" : "+v"(wdk0), "+v"(wdk1));
        {
          const LDSP u8 *ap = g10_lds.s.q[bf] + c * G10_QS + (k << 5);
          const x8_v4i a0 = *(const LDSP x8_v4i *)ap, a1 = *(const LDSP x8_v4i *)(ap + 16u);
          const LDSP f32x4 *dp = (const LDSP f32x4 *)(g10_lds.s.d[bf] + k * G10_TP + 8u * h);
          const f32x4 d0 = dp[0], d1 = dp[1];
          v8i cc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0, true, w0c, x8z, false);
          cc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1, true, w1c, cc, false);
          acc[0][0] += (wdk0 * d0.x) * (float)cc[0];
          acc[0][1] += (wdk1 * d0.y) * (float)cc[1];
          acc[0][2] += (wdk0 * d0.z) * (float)cc[2];
          acc[0][3] += (wdk1 * d0.w) * (float)cc[3];
          acc[0][4] += (wdk0 * d1.x) * (float)cc[4];
          acc[0][5] += (wdk1 * d1.y) * (float)cc[5];
          acc[0][6] += (wdk0 * d1.z) * (float)cc[6];
          acc[0][7] += (wdk1 * d1.w) * (float)cc[7];
          __asm__ volatile("" : "+v"(acc[0][0]));
        }
        {
          const LDSP u8 *ap = g10_lds.s.q[bf] + (16u + c) * G10_QS + (k << 5);
          const x8_v4i a0 = *(const LDSP x8_v4i *)ap, a1 = *(const LDSP x8_v4i *)(ap + 16u);
          const LDSP f32x4 *dp = (const LDSP f32x4 *)(g10_lds.s.d[bf] + k * G10_TP + 16u + 8u * h);
          const f32x4 d0 = dp[0], d1 = dp[1];
          v8i cc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0, true, w0c, x8z, false);
          cc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1, true, w1c, cc, false);
          acc[1][0] += (wdk0 * d0.x) * (float)cc[0];
          acc[1][1] += (wdk1 * d0.y) * (float)cc[1];
          acc[1][2] += (wdk0 * d0.z) * (float)cc[2];
          acc[1][3] += (wdk1 * d0.w) * (float)cc[3];
          acc[1][4] += (wdk0 * d1.x) * (float)cc[4];
          acc[1][5] += (wdk1 * d1.y) * (float)cc[5];
          acc[1][6] += (wdk0 * d1.z) * (float)cc[6];
          acc[1][7] += (wdk1 * d1.w) * (float)cc[7];
          __asm__ volatile("" : "+v"(acc[1][0]));
        }
        w0c = w0n;
        w1c = w1n;
        wdc = wdn;
      }
      wrow += G10_KB * wst;
      srow += G10_KB * sst;
      if (more) G10_STORE(bf ^ 1u);
      lbarrier();
      bf ^= 1u;
    }
    wrow -= (unsigned long)nb * wst;
    srow -= (unsigned long)nb * sst;
#undef G10_FETCH
#undef G10_STORE

    const u32 blk = w & 1u, wtok = w >> 1, b_idx = (rb >> 5) + blk, nb_eff = eff >> 5;
#pragma unroll
    for (u32 j = 0; j < G10_TT; j++)
#pragma unroll
      for (u32 v = 0; v < 8u; v++) {
        const u32 pj = 16u * j + 2u * v + h;
        if (pj < npp) g10_lds.y[pj][16u * w + c] = acc[j][v];
      }
    lbarrier();
    for (u32 pj = wtok; pj < npp; pj += 4u) {
      const u32 pid = list[pb + pj];
      const float g = g10_lds.y[pj][32u * blk + l];
      const float u = g10_lds.y[pj][64u + 32u * blk + l];
      const float gc = __builtin_fminf(__builtin_fmaxf(g, -88.0f), 88.0f);
      const float den = 1.0f + __builtin_exp2f(-gc * 1.4426950408889634f);
      const float inv = __builtin_amdgcn_rcpf(den);
      const float v = g * (inv * (2.0f - den * inv)) * u;
      quant_wave(v, b_idx, MQ + (unsigned long)pid * qstr, nb_eff);
    }
  }
}
#endif


#if defined(__GFX11__) && !defined(X8_SFX)
/* === Patch 12B: Half-precision RN ie_hc_upmix_rn_{f16,bf16}[_nt] (95v/w=16, NT half RN + dead-out skip + NT out!) === */
static inline __attribute__((always_inline)) float u12_ld_rn(const G u16 *p, const int is_bf16) {
  const u16 u = __builtin_nontemporal_load(p);
  if (is_bf16) return __builtin_bit_cast(float, ((u32)u) << 16);
  return (float)__builtin_bit_cast(f16, u);
}

static inline __attribute__((always_inline)) void hc_upmix_rn_half_body(
    const G u32 *qw, const G f16 *qs, const G u8 *xq, u32 xs, const G u16 *rn, u32 rns_h,
    const G float *nw, const G float *rs_inv, u32 rsis, G float *out, u32 bs, G u8 *qo, u32 qstr,
    u32 n, float escale, u32 T, const int is_bf16, const int nt_out) {
  const u32 d0 = wgid() * 32u, p0 = tokid() * URN_TP;
  if (p0 >= T) return;
  const u32 np = T - p0 < URN_TP ? T - p0 : URN_TP;
  const u32 t0 = tid(), w = t0 >> 5, l = lane(), h = l >> 4, c = l & 15u;
  const u32 rw = (w >> 1) * n + d0 + (w & 1u) * 16u;
  const G u8 *wrow = (const G u8 *)qw + (unsigned long)(rw + c) * 8u * 32u;
  const G f16 *srow = qs + (unsigned long)(rw + c) * 8u;

  u32x4 rq[URN_NQ];
  float rd[URN_ND];
#pragma unroll
  for (u32 s = 0; s < URN_NQ; s++) {
    const u32 i = t0 + NT * s, pj = i >> 4, o = i & 15u;
    rq[s] = *(const G u32x4 *)(xq + (unsigned long)(p0 + (pj < np ? pj : 0u)) * xs + o * 16u);
  }
#pragma unroll
  for (u32 s = 0; s < URN_ND; s++) {
    const u32 i = t0 + NT * s, dk = i >> 6, dj = i & 63u;
    rd[s] = ((const G float *)(xq + (unsigned long)(p0 + (dj < np ? dj : 0u)) * xs + 256u))[dk];
  }
  const urn_h4 sh0 = *(const G urn_h4 *)srow;
  const urn_h4 sh1 = *(const G urn_h4 *)(srow + 4u);
  const G u32x4 *wp0 = (const G u32x4 *)wrow;
  x8_v4i w0b[2], w1b[2];
  w0b[0] = __builtin_bit_cast(x8_v4i, wp0[0]);
  w1b[0] = __builtin_bit_cast(x8_v4i, wp0[1]);

#pragma unroll
  for (u32 s = 0; s < URN_NQ; s++) {
    const u32 i = t0 + NT * s, pj = i >> 4, o = i & 15u;
    *(LDSP u32x4 *)(urn_lds.s.q + pj * URN_QS + o * 16u) = rq[s];
  }
#pragma unroll
  for (u32 s = 0; s < URN_ND; s++) {
    const u32 i = t0 + NT * s, dk = i >> 6, dj = i & 63u, dm = dj & 15u;
    const u32 ld = dk * URN_TP + (dj & ~15u) + (dm & 1u) * 8u + (dm >> 1);
    urn_lds.s.d[ld] = rd[s];
  }
  const f32x4 wd0 = __builtin_convertvector(sh0, f32x4);
  const f32x4 wd1 = __builtin_convertvector(sh1, f32x4);
  const float wda[8] = {wd0.x, wd0.y, wd0.z, wd0.w, wd1.x, wd1.y, wd1.z, wd1.w};

  v8i x8z = (v8i)(0);
  __asm__ volatile("" : "+v"(x8z));
  f8 acc[URN_TT];
#pragma unroll
  for (u32 j = 0; j < URN_TT; j++) acc[j] = (f8)(0.0f);
  lbarrier();

#pragma unroll
  for (u32 k = 0; k < URN_KB; k++) {
    const u32 sc = k & 1u, sn = sc ^ 1u;
    if (k + 1u < URN_KB) {
      const G u32x4 *p = (const G u32x4 *)(wrow + ((k + 1u) << 5));
      w0b[sn] = __builtin_bit_cast(x8_v4i, p[0]);
      w1b[sn] = __builtin_bit_cast(x8_v4i, p[1]);
    }
    const float wdk0 = wda[k];
    float wdk1 = wdk0;
    __asm__ volatile("" : "+v"(wdk1));
#pragma unroll
    for (u32 j = 0; j < URN_TT; j++) {
      const LDSP u8 *ap = urn_lds.s.q + (16u * j + c) * URN_QS + (k << 5);
      const x8_v4i a0 = *(const LDSP x8_v4i *)ap, a1 = *(const LDSP x8_v4i *)(ap + 16u);
      const LDSP f32x4 *dp = (const LDSP f32x4 *)(urn_lds.s.d + k * URN_TP + 16u * j + 8u * h);
      const f32x4 d0p = dp[0], d1p = dp[1];
      v8i cc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0, true, w0b[sc], x8z, false);
      cc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1, true, w1b[sc], cc, false);
      acc[j][0] += (wdk0 * d0p.x) * (float)cc[0];
      acc[j][1] += (wdk1 * d0p.y) * (float)cc[1];
      acc[j][2] += (wdk0 * d0p.z) * (float)cc[2];
      acc[j][3] += (wdk1 * d0p.w) * (float)cc[3];
      acc[j][4] += (wdk0 * d1p.x) * (float)cc[4];
      acc[j][5] += (wdk1 * d1p.y) * (float)cc[5];
      acc[j][6] += (wdk0 * d1p.z) * (float)cc[6];
      acc[j][7] += (wdk1 * d1p.w) * (float)cc[7];
      __asm__ volatile("" : "+v"(acc[j]));
    }
  }

  float nwv[4];
#pragma unroll
  for (u32 s = 0; s < 4u; s++) nwv[s] = nw[s * n + d0 + l];

  lbarrier();
#pragma unroll
  for (u32 j = 0; j < 2u; j++)
#pragma unroll
    for (u32 v = 0; v < 8u; v++) {
      const u32 pj = 16u * j + 2u * v + h;
      if (pj < np) urn_lds.y[pj][16u * w + c] = acc[j][v];
    }
  float rv[4][4];
  f32x4 ri[4];
#pragma unroll
  for (u32 i = 0; i < 4u; i++) {
    const u32 pj = w + 8u * i, tv = p0 + (pj < np ? pj : 0u);
    const G u16 *rnp = (const G u16 *)((const G u8 *)rn + (unsigned long)tv * rns_h) + d0 + l;
    ri[i] = *(const G f32x4 *)((const G u8 *)rs_inv + (unsigned long)tv * rsis);
#pragma unroll
    for (u32 s = 0; s < 4u; s++) rv[i][s] = u12_ld_rn(rnp + s * n, is_bf16);
  }
  lbarrier();
#pragma unroll
  for (u32 i = 0; i < 4u; i++) {
    const u32 pj = w + 8u * i, t = p0 + pj;
    if (pj >= np) break;
    const float ria[4] = {ri[i].x, ri[i].y, ri[i].z, ri[i].w};
    float sum = 0.0f;
#pragma unroll
    for (u32 s = 0; s < 4u; s++) {
      const float xn_v = rv[i][s] * (ria[s] * nwv[s]);
      sum = __builtin_fmaf(xn_v, urn_fast_sigmoid(urn_lds.y[pj][32u * s + l]), sum);
    }
    const float yv = sum * escale;
    if (out) {
      G float *odst = (G float *)((G u8 *)out + (unsigned long)t * bs) + d0 + l;
      if (nt_out) __builtin_nontemporal_store(yv, odst);
      else *odst = yv;
    }
    if (qo) quant_wave(yv, (d0 + l) >> 5, qo + (unsigned long)t * qstr, n >> 5);
  }

  if (np > 32u) {
    lbarrier();
#pragma unroll
    for (u32 j = 0; j < 2u; j++)
#pragma unroll
      for (u32 v = 0; v < 8u; v++) {
        const u32 pj = 32u + 16u * j + 2u * v + h;
        if (pj < np) urn_lds.y[pj - 32u][16u * w + c] = acc[2u + j][v];
      }
#pragma unroll
    for (u32 i = 0; i < 4u; i++) {
      const u32 pj = 32u + w + 8u * i, tv = p0 + (pj < np ? pj : 0u);
      const G u16 *rnp = (const G u16 *)((const G u8 *)rn + (unsigned long)tv * rns_h) + d0 + l;
      ri[i] = *(const G f32x4 *)((const G u8 *)rs_inv + (unsigned long)tv * rsis);
#pragma unroll
      for (u32 s = 0; s < 4u; s++) rv[i][s] = u12_ld_rn(rnp + s * n, is_bf16);
    }
    lbarrier();
#pragma unroll
    for (u32 i = 0; i < 4u; i++) {
      const u32 pj = 32u + w + 8u * i, t = p0 + pj;
      if (pj >= np) break;
      const float ria[4] = {ri[i].x, ri[i].y, ri[i].z, ri[i].w};
      float sum = 0.0f;
#pragma unroll
      for (u32 s = 0; s < 4u; s++) {
        const float xn_v = rv[i][s] * (ria[s] * nwv[s]);
        sum = __builtin_fmaf(xn_v, urn_fast_sigmoid(urn_lds.y[pj - 32u][32u * s + l]), sum);
      }
      const float yv = sum * escale;
      if (out) {
        G float *odst = (G float *)((G u8 *)out + (unsigned long)t * bs) + d0 + l;
        if (nt_out) __builtin_nontemporal_store(yv, odst);
        else *odst = yv;
      }
      if (qo) quant_wave(yv, (d0 + l) >> 5, qo + (unsigned long)t * qstr, n >> 5);
    }
  }
}

KERNEL ie_hc_upmix_rn_f16(const G u32 *qw, const G f16 *qs, const G u8 *xq, u32 xs, const G u16 *rn, u32 rns_h,
                          const G float *nw, const G float *rs_inv, u32 rsis, G float *out, u32 bs, G u8 *qo, u32 qstr,
                          u32 n, float escale, u32 T) {
  hc_upmix_rn_half_body(qw, qs, xq, xs, rn, rns_h, nw, rs_inv, rsis, out, bs, qo, qstr, n, escale, T, 0, 0);
}
KERNEL ie_hc_upmix_rn_f16_nt(const G u32 *qw, const G f16 *qs, const G u8 *xq, u32 xs, const G u16 *rn, u32 rns_h,
                             const G float *nw, const G float *rs_inv, u32 rsis, G float *out, u32 bs, G u8 *qo, u32 qstr,
                             u32 n, float escale, u32 T) {
  hc_upmix_rn_half_body(qw, qs, xq, xs, rn, rns_h, nw, rs_inv, rsis, out, bs, qo, qstr, n, escale, T, 0, 1);
}
KERNEL ie_hc_upmix_rn_bf16(const G u32 *qw, const G f16 *qs, const G u8 *xq, u32 xs, const G u16 *rn, u32 rns_h,
                           const G float *nw, const G float *rs_inv, u32 rsis, G float *out, u32 bs, G u8 *qo, u32 qstr,
                           u32 n, float escale, u32 T) {
  hc_upmix_rn_half_body(qw, qs, xq, xs, rn, rns_h, nw, rs_inv, rsis, out, bs, qo, qstr, n, escale, T, 1, 0);
}
KERNEL ie_hc_upmix_rn_bf16_nt(const G u32 *qw, const G f16 *qs, const G u8 *xq, u32 xs, const G u16 *rn, u32 rns_h,
                              const G float *nw, const G float *rs_inv, u32 rsis, G float *out, u32 bs, G u8 *qo, u32 qstr,
                              u32 n, float escale, u32 T) {
  hc_upmix_rn_half_body(qw, qs, xq, xs, rn, rns_h, nw, rs_inv, rsis, out, bs, qo, qstr, n, escale, T, 1, 1);
}
#endif
