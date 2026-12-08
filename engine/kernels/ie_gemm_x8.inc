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
  /* nw loads hoisted above the WMMA loop: same values, latency hidden under it. */
  float nwv[4];
#pragma unroll
  for (u32 s = 0; s < 4u; s++) nwv[s] = nw[s * n + d0 + l];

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

/* r3_decode/verify_hc_shexp_pack: IE_HC_UPMIX_T8=3|4 -- High-MLP 4-deep ring-buffered HC upmix v2.
 * Fixes all 4 ISA bottlenecks of t8/t16:
 *   1. No DRAM qw/srow loads before ie_hc_silu (kills s_waitcnt vmcnt(0) DRAM stall on silu blk 0!).
 *   2. 8-wave cooperative silu+Q8 using urn_fast_sigmoid + 1/127 mul + 127*rcp_nr + rintf + DPP u32 ds_store_b32
 *      (0 v_div_scale_f32, 4x fewer LDS stores, up to 4x faster prep at T=2..7!).
 *   3. 4-deep ring buffer w0b[4]/w1b[4] issued right after silu BEFORE lbarrier() -> 8x b128 in flight
 *      at all times (4x deeper MLP than double-buffering!) while staying <= 96 VGPRs (w=16, 2 WGs/CU!).
 *   4. hcsh_quant_wave_u32 epilogue: 0 v_div_scale_f32 + rintf + coalesced u32 Q8 global stores (keeps exact asum!). */
static inline __attribute__((always_inline)) float hcsh_rcp_nr_x8(float x) {
  const float r = __builtin_amdgcn_rcpf(x);
  return r * __builtin_fmaf(-x, r, 2.0f);
}
static inline __attribute__((always_inline)) u32 hcsh_pack4_i8_x8(int qi) {
  const u32 qb = (u32)(u8)(i8)qi;
  const u32 q1 = (u32)__builtin_amdgcn_update_dpp((int)qb, (int)qb, 0xB1, 0xF, 0xF, false);
  const u32 p2 = qb | (q1 << 8);
  const u32 p2hi = (u32)__builtin_amdgcn_update_dpp((int)p2, (int)p2, 0x4E, 0xF, 0xF, false);
  return p2 | (p2hi << 16);
}
static inline __attribute__((always_inline)) void hcsh_quant_wave_u32(float v, u32 b, G u8 *q, u32 nb) {
  const u32 j = lane();
  const float amax = wave_max_pos(__builtin_fabsf(v));
  const float d = amax * (1.0f / 127.0f);
  const float inv_d = amax != 0.0f ? (127.0f * hcsh_rcp_nr_x8(amax)) : 0.0f;
  int qi = (int)__builtin_rintf(v * inv_d);
  qi = qi > 127 ? 127 : (qi < -127 ? -127 : qi);
  const u32 pack4 = hcsh_pack4_i8_x8(qi);
  if ((j & 3u) == 0u) *(G u32 *)(q + (unsigned long)b * 32ul + j) = pack4;
  const u32 s = wave_tree_u((u32)qi);
  if (j == 0u) {
    ((G float *)(q + (unsigned long)nb * 32ul))[b] = d;
    ((G u32 *)(q + (unsigned long)nb * 36ul))[b] = s;
  }
}

static inline __attribute__((always_inline)) void hc_upmix_rn_t8_v2_body(
    const G float *lo, u32 los, float sescale, const G u32 *qw, const G f16 *qs,
    const G float *rn, u32 rns, const G float *nw, const G float *rs_inv, u32 rsis,
    G float *out, u32 bs, G u8 *qo, u32 qstr, u32 n, float mescale, u32 T, const int nt_qw) {
  const u32 d0 = wgid() * 32u;
  const u32 t0 = tid(), w = t0 >> 5, l = lane(), h = l >> 4, c = l & 15u;
  const u32 rw = (w >> 1) * n + d0 + (w & 1u) * 16u;
  const G u32x4 *wp = (const G u32x4 *)((const G u8 *)qw + (unsigned long)(rw + c) * 8u * 32u);
  const G f16 *srow = qs + (unsigned long)(rw + c) * 8u;

  /* 1. 8-wave cooperative ie_hc_silu + Q8 quant into urn8_lds.s (0 DRAM loads in vmcnt FIFO, 0 v_div_scale_f32!) */
  const u32 ntb = T * 8u;
#pragma clang loop unroll(disable)
  for (u32 tb = w; tb < ntb; tb += 8u) {
    const u32 tok = tb >> 3, blk = tb & 7u;
    const G float *lt = (const G float *)((const G u8 *)lo + (unsigned long)tok * los);
    const float v = lt[blk * 32u + l] * sescale;
    const float yv = v * urn_fast_sigmoid(v);
    const float amax = wave_max_pos(__builtin_fabsf(yv));
    const float d = amax * (1.0f / 127.0f);
    const float inv_d = amax != 0.0f ? (127.0f * hcsh_rcp_nr_x8(amax)) : 0.0f;
    int qi = (int)__builtin_rintf(yv * inv_d);
    qi = qi > 127 ? 127 : (qi < -127 ? -127 : qi);
    const u32 pack4 = hcsh_pack4_i8_x8(qi);
    LDSP u8 *qp = urn8_lds.s.q + tok * URN_QS;
    if ((l & 3u) == 0u) *(LDSP u32 *)(qp + blk * 32u + l) = pack4;
    if (l == 0u) urn8_lds.s.d[blk * 16u + ((tok & 1u) * 8u + (tok >> 1))] = d;
  }

  /* 2. Issue scales + k=0..3 (8x b128 burst!) RIGHT BEFORE lbarrier() for 4x deeper MLP! */
  const urn_h4 sh0 = *(const G urn_h4 *)srow;
  const urn_h4 sh1 = *(const G urn_h4 *)(srow + 4u);
  x8_v4i w0b[4], w1b[4];
#pragma unroll
  for (u32 p = 0u; p < 4u; p++) {
    w0b[p] = __builtin_bit_cast(x8_v4i, nt_qw ? __builtin_nontemporal_load(wp + 2u * p)      : wp[2u * p]);
    w1b[p] = __builtin_bit_cast(x8_v4i, nt_qw ? __builtin_nontemporal_load(wp + 2u * p + 1u) : wp[2u * p + 1u]);
  }
  lbarrier();

  const f32x4 wd0 = __builtin_convertvector(sh0, f32x4);
  const f32x4 wd1 = __builtin_convertvector(sh1, f32x4);
  const float wda[8] = {wd0.x, wd0.y, wd0.z, wd0.w, wd1.x, wd1.y, wd1.z, wd1.w};

  /* 3. 4-deep ring-buffered k=0..7 WMMA (8x b128 in flight across k=0..3!) */
  v8i x8z = (v8i)(0);
  __asm__ volatile("" : "+v"(x8z));
  f32x4 acc = (f32x4)(0.0f);

#pragma unroll
  for (u32 k = 0u; k < 8u; k++) {
    const u32 slot = k & 3u;
    const LDSP u8 *ap = urn8_lds.s.q + c * URN_QS + (k << 5);
    const x8_v4i a0 = *(const LDSP x8_v4i *)ap, a1 = *(const LDSP x8_v4i *)(ap + 16u);
    const f32x4 d0v = *(const LDSP f32x4 *)(urn8_lds.s.d + k * 16u + 8u * h);
    v8i cc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0, true, w0b[slot], x8z, false);
    cc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1, true, w1b[slot], cc, false);
    if (k + 4u < 8u) {
      w0b[slot] = __builtin_bit_cast(x8_v4i, nt_qw ? __builtin_nontemporal_load(wp + 2u * (k + 4u))      : wp[2u * (k + 4u)]);
      w1b[slot] = __builtin_bit_cast(x8_v4i, nt_qw ? __builtin_nontemporal_load(wp + 2u * (k + 4u) + 1u) : wp[2u * (k + 4u) + 1u]);
    }
    const float wdk = wda[k];
    acc.x += (wdk * d0v.x) * (float)cc[0];
    acc.y += (wdk * d0v.y) * (float)cc[1];
    acc.z += (wdk * d0v.z) * (float)cc[2];
    acc.w += (wdk * d0v.w) * (float)cc[3];
    __asm__ volatile("" : "+v"(acc));
  }

  /* 4. Preload temporal rn + nw while synchronizing urn8_lds.y, then fast coalesced Q8 store! */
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
    if (qo) hcsh_quant_wave_u32(yv, (d0 + l) >> 5, qo + (unsigned long)w * qstr, n >> 5);
  }
}

KERNEL ie_hc_upmix_rn_t8_v2(const G float *lo, u32 los, float sescale, const G u32 *qw, const G f16 *qs,
                            const G float *rn, u32 rns, const G float *nw, const G float *rs_inv, u32 rsis,
                            G float *out, u32 bs, G u8 *qo, u32 qstr, u32 n, float mescale, u32 T) {
  hc_upmix_rn_t8_v2_body(lo, los, sescale, qw, qs, rn, rns, nw, rs_inv, rsis, out, bs, qo, qstr, n, mescale, T, 0);
}

KERNEL ie_hc_upmix_rn_t8_v2_nt(const G float *lo, u32 los, float sescale, const G u32 *qw, const G f16 *qs,
                               const G float *rn, u32 rns, const G float *nw, const G float *rs_inv, u32 rsis,
                               G float *out, u32 bs, G u8 *qo, u32 qstr, u32 n, float mescale, u32 T) {
  hc_upmix_rn_t8_v2_body(lo, los, sescale, qw, qs, rn, rns, nw, rs_inv, rsis, out, bs, qo, qstr, n, mescale, T, 1);
}

static inline __attribute__((always_inline)) void hc_upmix_rn_t16_v2_body(
    const G float *lo, u32 los, float sescale, const G u32 *qw, const G f16 *qs,
    const G float *rn, u32 rns, const G float *nw, const G float *rs_inv, u32 rsis,
    G float *out, u32 bs, G u8 *qo, u32 qstr, u32 n, float mescale, u32 T, const int nt_qw) {
  const u32 d0 = wgid() * 32u;
  const u32 t0 = tid(), w = t0 >> 5, l = lane(), h = l >> 4, c = l & 15u;
  const u32 rw = (w >> 1) * n + d0 + (w & 1u) * 16u;
  const G u32x4 *wp = (const G u32x4 *)((const G u8 *)qw + (unsigned long)(rw + c) * 8u * 32u);
  const G f16 *srow = qs + (unsigned long)(rw + c) * 8u;

  /* 1. 8-wave cooperative ie_hc_silu + Q8 quant into urn16_lds.s (0 DRAM loads in vmcnt FIFO, 0 v_div_scale_f32!) */
  const u32 ntb = T * 8u;
#pragma clang loop unroll(disable)
  for (u32 tb = w; tb < ntb; tb += 8u) {
    const u32 tok = tb >> 3, blk = tb & 7u;
    const G float *lt = (const G float *)((const G u8 *)lo + (unsigned long)tok * los);
    const float v = lt[blk * 32u + l] * sescale;
    const float yv = v * urn_fast_sigmoid(v);
    const float amax = wave_max_pos(__builtin_fabsf(yv));
    const float d = amax * (1.0f / 127.0f);
    const float inv_d = amax != 0.0f ? (127.0f * hcsh_rcp_nr_x8(amax)) : 0.0f;
    int qi = (int)__builtin_rintf(yv * inv_d);
    qi = qi > 127 ? 127 : (qi < -127 ? -127 : qi);
    const u32 pack4 = hcsh_pack4_i8_x8(qi);
    LDSP u8 *qp = urn16_lds.s.q + tok * URN_QS;
    if ((l & 3u) == 0u) *(LDSP u32 *)(qp + blk * 32u + l) = pack4;
    if (l == 0u) urn16_lds.s.d[blk * 16u + ((tok & 1u) * 8u + (tok >> 1))] = d;
  }

  /* 2. Issue scales + k=0..3 (8x b128 burst!) RIGHT BEFORE lbarrier() for 4x deeper MLP! */
  const urn_h4 sh0 = *(const G urn_h4 *)srow;
  const urn_h4 sh1 = *(const G urn_h4 *)(srow + 4u);
  x8_v4i w0b[4], w1b[4];
#pragma unroll
  for (u32 p = 0u; p < 4u; p++) {
    w0b[p] = __builtin_bit_cast(x8_v4i, nt_qw ? __builtin_nontemporal_load(wp + 2u * p)      : wp[2u * p]);
    w1b[p] = __builtin_bit_cast(x8_v4i, nt_qw ? __builtin_nontemporal_load(wp + 2u * p + 1u) : wp[2u * p + 1u]);
  }
  lbarrier();

  const f32x4 wd0 = __builtin_convertvector(sh0, f32x4);
  const f32x4 wd1 = __builtin_convertvector(sh1, f32x4);
  const float wda[8] = {wd0.x, wd0.y, wd0.z, wd0.w, wd1.x, wd1.y, wd1.z, wd1.w};

  /* 3. 4-deep ring-buffered k=0..7 WMMA computing ALL 16 tokens in 1 pass! */
  v8i x8z = (v8i)(0);
  __asm__ volatile("" : "+v"(x8z));
  f32x4 acc0 = (f32x4)(0.0f), acc1 = (f32x4)(0.0f);

#pragma unroll
  for (u32 k = 0u; k < 8u; k++) {
    const u32 slot = k & 3u;
    const LDSP u8 *ap = urn16_lds.s.q + c * URN_QS + (k << 5);
    const x8_v4i a0 = *(const LDSP x8_v4i *)ap, a1 = *(const LDSP x8_v4i *)(ap + 16u);
    const LDSP f32x4 *dp = (const LDSP f32x4 *)(urn16_lds.s.d + k * 16u + 8u * h);
    const f32x4 d0v = dp[0], d1v = dp[1];
    v8i cc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0, true, w0b[slot], x8z, false);
    cc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1, true, w1b[slot], cc, false);
    if (k + 4u < 8u) {
      w0b[slot] = __builtin_bit_cast(x8_v4i, nt_qw ? __builtin_nontemporal_load(wp + 2u * (k + 4u))      : wp[2u * (k + 4u)]);
      w1b[slot] = __builtin_bit_cast(x8_v4i, nt_qw ? __builtin_nontemporal_load(wp + 2u * (k + 4u) + 1u) : wp[2u * (k + 4u) + 1u]);
    }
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
    if (qo) hcsh_quant_wave_u32(yv, (d0 + l) >> 5, qo + (unsigned long)w * qstr, n >> 5);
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
    if (qo) hcsh_quant_wave_u32(yv, (d0 + l) >> 5, qo + (unsigned long)tok * qstr, n >> 5);
  }
}

KERNEL ie_hc_upmix_rn_t16_v2(const G float *lo, u32 los, float sescale, const G u32 *qw, const G f16 *qs,
                             const G float *rn, u32 rns, const G float *nw, const G float *rs_inv, u32 rsis,
                             G float *out, u32 bs, G u8 *qo, u32 qstr, u32 n, float mescale, u32 T) {
  hc_upmix_rn_t16_v2_body(lo, los, sescale, qw, qs, rn, rns, nw, rs_inv, rsis, out, bs, qo, qstr, n, mescale, T, 0);
}

KERNEL ie_hc_upmix_rn_t16_v2_nt(const G float *lo, u32 los, float sescale, const G u32 *qw, const G f16 *qs,
                                const G float *rn, u32 rns, const G float *nw, const G float *rs_inv, u32 rsis,
                                G float *out, u32 bs, G u8 *qo, u32 qstr, u32 n, float mescale, u32 T) {
  hc_upmix_rn_t16_v2_body(lo, los, sescale, qw, qs, rn, rns, nw, rs_inv, rsis, out, bs, qo, qstr, n, mescale, T, 1);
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

  x8_v4i w0[2], w1[2];
  q6_h4 sh;
  {
    const G u32x4 *p = (const G u32x4 *)wrow;
    w0[0] = __builtin_bit_cast(x8_v4i, p[0]);
    w1[0] = __builtin_bit_cast(x8_v4i, p[1]);
    sh = *(const G q6_h4 *)srow;
  }
  Q10_FETCH(0u);
  Q10_STORE(0u);
  lbarrier();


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
#if defined(__GFX11__) && !defined(X8_SFX)
/* === Patch 14: q8w_260x32 + LPT MoE worklist + L2-pinned atomic down === */

/* 14A. Dedicated 260x32 Q8_0 INT8 WMMA GEMM (118v / 12w = 3 WGs/CU, 16,896 B LDS, 0-ULP bitwise exact) */
#define Q260_KB 4u
#define Q260_TP 32u
#define Q260_QS (Q260_KB * 32u + 16u) /* 144 B/tok */
static LDS union {
  struct {
    u8 q[2][Q260_TP * Q260_QS];    /*  9,216 B */
    float d[2][Q260_KB * Q260_TP]; /*  1,024 B -> 10,240 B */
  } s;
  float y[16u][264u];              /* 16,896 B (unioned -> 3 WGs/CU!) */
} q260_lds __attribute__((aligned(16)));

static inline __attribute__((always_inline)) void q14_260x32_body(
    const G u32 *qw, const G f16 *qs, const G u8 *xq, G float *y, u32 rows, u32 nb,
    const G float *bias, const G float *res, u32 T, u32 xs, u32 ys, u32 rs, const int nt_x) {
  (void)rows;
  const u32 p0 = wgid() * Q260_TP;
  if (p0 >= T) return;
  const u32 npp = T - p0 < Q260_TP ? T - p0 : Q260_TP;
  const u32 t0 = tid(), w = t0 >> 5, l = lane(), h = l >> 4, c = l & 15u;

  /* 8 waves x 32 rows = rows 0..255 (r0 = w*32 + c, r1 = w*32 + 16 + c) */
  const u32 r0 = w * 32u + c, r1 = r0 + 16u;
  const unsigned long nb32 = (unsigned long)nb * 32u;
  const G u8 *wrow0 = (const G u8 *)qw + (unsigned long)r0 * nb32;
  const G f16 *srow0 = qs + (unsigned long)r0 * nb;
  const unsigned long w_d16 = 16ul * nb32;
  const unsigned long s_d16 = 16ul * nb;

  /* X fetch: 32 tokens x 4 blocks x 32 B = 4096 B -> 1 u32x4 per thread */
  const u32 pj_q = t0 >> 3, o_q = t0 & 7u;
  const G u8 *xp = xq + (unsigned long)(p0 + (pj_q < npp ? pj_q : 0u)) * xs + o_q * 16u;

  const u32 dk = t0 >> 5, dj = t0 & 31u;
  const u32 has_d = t0 < Q260_KB * Q260_TP;
  const G float *xd = (const G float *)(xq + (unsigned long)(p0 + (dj < npp ? dj : 0u)) * xs + 32u * nb) + dk;

  u32x4 rq;
  float rd = 0.0f;
#define Q260_FETCH(kb0_)                                                                          \
  do {                                                                                            \
    const G u32x4 *px = (const G u32x4 *)(xp + ((kb0_) << 5));                                    \
    rq = nt_x ? __builtin_nontemporal_load(px) : *px;                                             \
    if (has_d) rd = nt_x ? __builtin_nontemporal_load(xd + (kb0_)) : xd[(kb0_)];                  \
  } while (0)
#define Q260_STORE(bf_)                                                                           \
  do {                                                                                            \
    const u32 _lq = (t0 >> 3) * Q260_QS + (t0 & 7u) * 16u;                                        \
    *(LDSP u32x4 *)(q260_lds.s.q[bf_] + _lq) = rq;                                                \
    if (has_d) {                                                                                  \
      const u32 _dj = t0 & 31u, _dm = _dj & 15u;                                                  \
      const u32 _ld = (t0 >> 5) * Q260_TP + (_dj & ~15u) + (_dm & 1u) * 8u + (_dm >> 1);          \
      q260_lds.s.d[bf_][_ld] = rd;                                                                \
    }                                                                                             \
  } while (0)

  v8i x8z = (v8i)(0);
  __asm__ volatile("" : "+v"(x8z));
  f8 acc0[2], acc1[2], acce;
  acc0[0] = (f8)(0.0f); acc0[1] = (f8)(0.0f);
  acc1[0] = (f8)(0.0f); acc1[1] = (f8)(0.0f);
  acce = (f8)(0.0f);

  Q260_FETCH(0u);
  Q260_STORE(0u);
  lbarrier();

  x8_v4i w0c = __builtin_bit_cast(x8_v4i, ((const G u32x4 *)wrow0)[0]);
  x8_v4i w1c = __builtin_bit_cast(x8_v4i, ((const G u32x4 *)wrow0)[1]);
  float wd0c = (float)srow0[0];

  u32 bf = 0u;
  for (u32 kb0 = 0u; kb0 < nb; kb0 += Q260_KB) {
    const int more = kb0 + Q260_KB < nb;
    const u32 w_next = more ? (Q260_KB << 5) : 0u;
    const u32 s_next = more ? Q260_KB : 0u;
    if (more) Q260_FETCH(kb0 + Q260_KB);

#pragma clang loop unroll(disable)
    for (u32 k = 0; k < Q260_KB; k++) {
      u32 l_k = l;
      __asm__ volatile("" : "+v"(l_k));
      const u32 ck = l_k & 15u, hk = l_k >> 4;
      /* Row-tile 0 (rows w*32 + 0..15) */
      {
        float wk0 = wd0c, wk1 = wd0c;
        __asm__ volatile("" : "+v"(wk0), "+v"(wk1));
        {
          const LDSP u8 *ap = q260_lds.s.q[bf] + ck * Q260_QS + (k << 5);
          const x8_v4i a0 = *(const LDSP x8_v4i *)ap, a1 = *(const LDSP x8_v4i *)(ap + 16u);
          const LDSP f32x4 *dp = (const LDSP f32x4 *)(q260_lds.s.d[bf] + k * Q260_TP + 8u * hk);
          const f32x4 d0 = dp[0], d1 = dp[1];
          v8i cc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0, true, w0c, x8z, false);
          cc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1, true, w1c, cc, false);
          acc0[0][0] += (wk0 * d0.x) * (float)cc[0]; acc0[0][1] += (wk1 * d0.y) * (float)cc[1];
          acc0[0][2] += (wk0 * d0.z) * (float)cc[2]; acc0[0][3] += (wk1 * d0.w) * (float)cc[3];
          acc0[0][4] += (wk0 * d1.x) * (float)cc[4]; acc0[0][5] += (wk1 * d1.y) * (float)cc[5];
          acc0[0][6] += (wk0 * d1.z) * (float)cc[6]; acc0[0][7] += (wk1 * d1.w) * (float)cc[7];
          __asm__ volatile("" : "+v"(acc0[0]));
        }
        {
          const LDSP u8 *ap = q260_lds.s.q[bf] + (16u + ck) * Q260_QS + (k << 5);
          const x8_v4i a0 = *(const LDSP x8_v4i *)ap, a1 = *(const LDSP x8_v4i *)(ap + 16u);
          const LDSP f32x4 *dp = (const LDSP f32x4 *)(q260_lds.s.d[bf] + k * Q260_TP + 16u + 8u * hk);
          const f32x4 d0 = dp[0], d1 = dp[1];
          v8i cc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0, true, w0c, x8z, false);
          cc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1, true, w1c, cc, false);
          acc0[1][0] += (wk0 * d0.x) * (float)cc[0]; acc0[1][1] += (wk1 * d0.y) * (float)cc[1];
          acc0[1][2] += (wk0 * d0.z) * (float)cc[2]; acc0[1][3] += (wk1 * d0.w) * (float)cc[3];
          acc0[1][4] += (wk0 * d1.x) * (float)cc[4]; acc0[1][5] += (wk1 * d1.y) * (float)cc[5];
          acc0[1][6] += (wk0 * d1.z) * (float)cc[6]; acc0[1][7] += (wk1 * d1.w) * (float)cc[7];
          __asm__ volatile("" : "+v"(acc0[1]));
        }
      }

      /* Row-tile 1 (rows w*32 + 16..31) reusing w0c/w1c registers (W fits 100% in 4 MB L2) */
      {
        const G u32x4 *p1 = (const G u32x4 *)(wrow0 + w_d16 + (k << 5));
        w0c = __builtin_bit_cast(x8_v4i, p1[0]);
        w1c = __builtin_bit_cast(x8_v4i, p1[1]);
        wd0c = (float)srow0[s_d16 + k];
        float wk0 = wd0c, wk1 = wd0c;
        __asm__ volatile("" : "+v"(wk0), "+v"(wk1));
        {
          const LDSP u8 *ap = q260_lds.s.q[bf] + ck * Q260_QS + (k << 5);
          const x8_v4i a0 = *(const LDSP x8_v4i *)ap, a1 = *(const LDSP x8_v4i *)(ap + 16u);
          const LDSP f32x4 *dp = (const LDSP f32x4 *)(q260_lds.s.d[bf] + k * Q260_TP + 8u * hk);
          const f32x4 d0 = dp[0], d1 = dp[1];
          v8i cc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0, true, w0c, x8z, false);
          cc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1, true, w1c, cc, false);
          acc1[0][0] += (wk0 * d0.x) * (float)cc[0]; acc1[0][1] += (wk1 * d0.y) * (float)cc[1];
          acc1[0][2] += (wk0 * d0.z) * (float)cc[2]; acc1[0][3] += (wk1 * d0.w) * (float)cc[3];
          acc1[0][4] += (wk0 * d1.x) * (float)cc[4]; acc1[0][5] += (wk1 * d1.y) * (float)cc[5];
          acc1[0][6] += (wk0 * d1.z) * (float)cc[6]; acc1[0][7] += (wk1 * d1.w) * (float)cc[7];
          __asm__ volatile("" : "+v"(acc1[0]));
        }
        {
          const LDSP u8 *ap = q260_lds.s.q[bf] + (16u + ck) * Q260_QS + (k << 5);
          const x8_v4i a0 = *(const LDSP x8_v4i *)ap, a1 = *(const LDSP x8_v4i *)(ap + 16u);
          const LDSP f32x4 *dp = (const LDSP f32x4 *)(q260_lds.s.d[bf] + k * Q260_TP + 16u + 8u * hk);
          const f32x4 d0 = dp[0], d1 = dp[1];
          v8i cc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0, true, w0c, x8z, false);
          cc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1, true, w1c, cc, false);
          acc1[1][0] += (wk0 * d0.x) * (float)cc[0]; acc1[1][1] += (wk1 * d0.y) * (float)cc[1];
          acc1[1][2] += (wk0 * d0.z) * (float)cc[2]; acc1[1][3] += (wk1 * d0.w) * (float)cc[3];
          acc1[1][4] += (wk0 * d1.x) * (float)cc[4]; acc1[1][5] += (wk1 * d1.y) * (float)cc[5];
          acc1[1][6] += (wk0 * d1.z) * (float)cc[6]; acc1[1][7] += (wk1 * d1.w) * (float)cc[7];
          __asm__ volatile("" : "+v"(acc1[1]));
        }
      }

      /* Extra 4 rows 256..259: wave 0 does j=0, wave 1 does j=1 (wave-uniform branch) */
      if (w < 2u) {
        const unsigned long bi_e = (unsigned long)(256u + (ck & 3u)) * nb + (kb0 + k);
        const G u32x4 *pe = (const G u32x4 *)((const G u8 *)qw + bi_e * 32u);
        const x8_v4i we0 = __builtin_bit_cast(x8_v4i, pe[0]);
        const x8_v4i we1 = __builtin_bit_cast(x8_v4i, pe[1]);
        const float wdke = (float)qs[bi_e];
        const LDSP u8 *ap = q260_lds.s.q[bf] + (16u * w + ck) * Q260_QS + (k << 5);
        const x8_v4i a0 = *(const LDSP x8_v4i *)ap, a1 = *(const LDSP x8_v4i *)(ap + 16u);
        const LDSP f32x4 *dp = (const LDSP f32x4 *)(q260_lds.s.d[bf] + k * Q260_TP + 16u * w + 8u * hk);
        const f32x4 d0 = dp[0], d1 = dp[1];
        v8i cce = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0, true, we0, x8z, false);
        cce = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1, true, we1, cce, false);
        acce[0] += (wdke * d0.x) * (float)cce[0]; acce[1] += (wdke * d0.y) * (float)cce[1];
        acce[2] += (wdke * d0.z) * (float)cce[2]; acce[3] += (wdke * d0.w) * (float)cce[3];
        acce[4] += (wdke * d1.x) * (float)cce[4]; acce[5] += (wdke * d1.y) * (float)cce[5];
        acce[6] += (wdke * d1.z) * (float)cce[6]; acce[7] += (wdke * d1.w) * (float)cce[7];
        __asm__ volatile("" : "+v"(acce));
      }

      /* Prefetch next k's r0 weights */
      const u32 w_off_n = (k + 1u < Q260_KB) ? ((k + 1u) << 5) : w_next;
      const u32 s_off_n = (k + 1u < Q260_KB) ? (k + 1u) : s_next;
      const G u32x4 *p0n = (const G u32x4 *)(wrow0 + w_off_n);
      w0c = __builtin_bit_cast(x8_v4i, p0n[0]);
      w1c = __builtin_bit_cast(x8_v4i, p0n[1]);
      wd0c = (float)srow0[s_off_n];
    }
    wrow0 += Q260_KB * 32u; srow0 += Q260_KB;
    if (more) Q260_STORE(bf ^ 1u);
    lbarrier();
    bf ^= 1u;
  }
#undef Q260_FETCH
#undef Q260_STORE

  const float bv0 = bias ? bias[r0] : 0.0f;
  const float bv1 = bias ? bias[r1] : 0.0f;
  const float bve = (bias && w < 2u && c < 4u) ? bias[256u + c] : 0.0f;

  /* Two 16-token coalesced epilogue passes via q260_lds.y[16][264] */
#pragma unroll
  for (u32 j = 0; j < 2u; j++) {
    const u32 j0 = 16u * j;
    if (j0 >= npp) break;
    const u32 nj = (npp - j0 < 16u) ? (npp - j0) : 16u;
    if (j > 0u) lbarrier();
#pragma unroll
    for (u32 v = 0; v < 8u; v++) {
      const u32 pj = 2u * v + h;
      if (pj < nj) {
        q260_lds.y[pj][r0] = acc0[j][v] + bv0;
        q260_lds.y[pj][r1] = acc1[j][v] + bv1;
        if (w == j && c < 4u) q260_lds.y[pj][256u + c] = acce[v] + bve;
      }
    }
    lbarrier();
    for (u32 pj = w; pj < nj; pj += 8u) {
      const u32 pid = p0 + j0 + pj;
      G float *dst = y + (unsigned long)pid * ys;
      const G float *rp = res ? res + (unsigned long)pid * rs : 0;
#pragma unroll
      for (u32 ci = 0u; ci < 8u; ci++) {
        const u32 col = ci * 32u + l;
        float val = q260_lds.y[pj][col];
        if (rp) val += rp[col];
        dst[col] = val;
      }
      if (l < 4u) {
        const u32 col = 256u + l;
        float val = q260_lds.y[pj][col];
        if (rp) val += rp[col];
        dst[col] = val;
      }
    }
  }
}

KERNEL ie_gemm_q8w_260x32(const G u32 *qw, const G f16 *qs, const G u8 *xq, G float *y, u32 rows, u32 nb,
                          const G float *bias, const G float *res, u32 T, u32 xs, u32 ys, u32 rs) {
  q14_260x32_body(qw, qs, xq, y, rows, nb, bias, res, T, xs, ys, rs, 0);
}

KERNEL ie_gemm_q8w_260x32_ntx(const G u32 *qw, const G f16 *qs, const G u8 *xq, G float *y, u32 rows, u32 nb,
                              const G float *bias, const G float *res, u32 T, u32 xs, u32 ys, u32 rs) {
  q14_260x32_body(qw, qs, xq, y, rows, nb, bias, res, T, xs, ys, rs, 1);
}

/* 14B/14C helper: 1-WG 4-bucket LPT dynamic tile worklist packer (~2 us, 35v / 16w) */
static LDS struct {
  u32 b_nt[4][256];
  u32 w_tot[4][8];
} wl14_lds;

KERNEL ie_moe_tile_pack(const G u32 *offs, G u32 *tiles, G u32 *ntiles, u32 n_exp, u32 tile_sz) {
  const u32 t = tid(), w = t >> 5, l = lane();
  u32 p0 = 0u, nt = 0u, bkt = 3u;
  if (t < n_exp) {
    p0 = offs[t];
    const u32 p1 = offs[t + 1u];
    const u32 cnt = p1 > p0 ? (p1 - p0) : 0u;
    nt = cnt ? ((cnt + tile_sz - 1u) / tile_sz) : 0u;
    bkt = (nt >= 8u) ? 0u : ((nt >= 4u) ? 1u : ((nt >= 2u) ? 2u : 3u));
  }
#pragma unroll
  for (u32 b = 0u; b < 4u; b++) {
    const u32 v = (nt && bkt == b) ? nt : 0u;
    u32 x = v;
    for (u32 d = 1u; d < 32u; d <<= 1u) {
      const u32 y = (u32)__builtin_amdgcn_ds_bpermute((int)((l - d) << 2), (int)x);
      if (l >= d) x += y;
    }
    wl14_lds.b_nt[b][t] = x - v;
    if (l == 31u) wl14_lds.w_tot[b][w] = x;
  }
  lbarrier();
  if (t == 0u) {
    u32 run = 0u;
    for (u32 b = 0u; b < 4u; b++) {
      for (u32 q = 0u; q < 8u; q++) {
        const u32 wt = wl14_lds.w_tot[b][q];
        wl14_lds.w_tot[b][q] = run;
        run += wt;
      }
    }
    ntiles[0] = run;
  }
  lbarrier();
  if (nt) {
    const u32 base = wl14_lds.w_tot[bkt][w] + wl14_lds.b_nt[bkt][t];
    const u32 e_tag = t | ((nt == 1u) ? 0x80000000u : 0u);
    for (u32 k = 0u; k < nt; k++) {
      tiles[2u * (base + k) + 0u] = e_tag;
      tiles[2u * (base + k) + 1u] = p0 + k * tile_sz;
    }
  }
}

/* 14B-1. 1-pass LPT worklist gate/up+SwiGLU+Q8 (TP=32 KB=4, iu8 VOPD, 94v / 16w, 0-ULP bitwise exact) */
KERNEL ie_gemm_x8_gul_wl32(const G u32 *qw0, const G u16 *qs0, const G u8 *X, G u8 *MQ, u32 eff, u32 nb,
                           const G u32 *list, const G u32 *offs, const G u32 *tiles, const G u32 *ntiles,
                           u32 qwn, u32 qsn, u32 xs, u32 qstr, u32 xdiv, u32 kind) {
  const u32 tid_wl = tokid();
  if (tid_wl >= ntiles[0]) return;
  const u32 rb = wgid() * 64u;
  if (rb >= eff) return;
  const u32 e = tiles[2u * tid_wl] & 0x7FFFFFFFu;
  const u32 pb = tiles[2u * tid_wl + 1u];
  const u32 p1 = offs[e + 1u];
  const u32 npp = p1 - pb < G10_TP ? p1 - pb : G10_TP;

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
#define GWL_FETCH(kb0_)                                               \
  do {                                                                \
    rq = *(const G u32x4 *)(xp + ((kb0_) << 5));                      \
    if (has_d) rd = xd[(kb0_)];                                       \
  } while (0)
#define GWL_STORE(bf_)                                                \
  do {                                                                \
    *(LDSP u32x4 *)(g10_lds.s.q[bf_] + lq) = rq;                      \
    if (has_d) g10_lds.s.d[bf_][ld] = rd;                             \
  } while (0)

  v8i x8z = (v8i)(0);
  __asm__ volatile("" : "+v"(x8z));
  float acc[G10_TT][8];
#pragma unroll
  for (u32 j = 0; j < G10_TT; j++)
#pragma unroll
    for (u32 v = 0; v < 8u; v++) acc[j][v] = 0.0f;

  GWL_FETCH(0u);
  GWL_STORE(0u);
  lbarrier();

  x8_v4i w0c = __builtin_bit_cast(x8_v4i, ((const G u32x4 *)wrow)[0]);
  x8_v4i w1c = __builtin_bit_cast(x8_v4i, ((const G u32x4 *)wrow)[1]);
  float wdc = (float)srow[0];

  u32 bf = 0u;
  for (u32 kb0 = 0u; kb0 < nb; kb0 += G10_KB) {
    const int more = kb0 + G10_KB < nb;
    const u32 w_next = more ? (G10_KB * wst) : 0u;
    const u32 s_next = more ? (G10_KB * sst) : 0u;
    if (more) GWL_FETCH(kb0 + G10_KB);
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
        acc[0][0] += (wdk0 * d0.x) * (float)cc[0]; acc[0][1] += (wdk1 * d0.y) * (float)cc[1];
        acc[0][2] += (wdk0 * d0.z) * (float)cc[2]; acc[0][3] += (wdk1 * d0.w) * (float)cc[3];
        acc[0][4] += (wdk0 * d1.x) * (float)cc[4]; acc[0][5] += (wdk1 * d1.y) * (float)cc[5];
        acc[0][6] += (wdk0 * d1.z) * (float)cc[6]; acc[0][7] += (wdk1 * d1.w) * (float)cc[7];
        __asm__ volatile("" : "+v"(acc[0][0]));
      }
      {
        const LDSP u8 *ap = g10_lds.s.q[bf] + (16u + c) * G10_QS + (k << 5);
        const x8_v4i a0 = *(const LDSP x8_v4i *)ap, a1 = *(const LDSP x8_v4i *)(ap + 16u);
        const LDSP f32x4 *dp = (const LDSP f32x4 *)(g10_lds.s.d[bf] + k * G10_TP + 16u + 8u * h);
        const f32x4 d0 = dp[0], d1 = dp[1];
        v8i cc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0, true, w0c, x8z, false);
        cc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1, true, w1c, cc, false);
        acc[1][0] += (wdk0 * d0.x) * (float)cc[0]; acc[1][1] += (wdk1 * d0.y) * (float)cc[1];
        acc[1][2] += (wdk0 * d0.z) * (float)cc[2]; acc[1][3] += (wdk1 * d0.w) * (float)cc[3];
        acc[1][4] += (wdk0 * d1.x) * (float)cc[4]; acc[1][5] += (wdk1 * d1.y) * (float)cc[5];
        acc[1][6] += (wdk0 * d1.z) * (float)cc[6]; acc[1][7] += (wdk1 * d1.w) * (float)cc[7];
        __asm__ volatile("" : "+v"(acc[1][0]));
      }
      w0c = w0n; w1c = w1n; wdc = wdn;
    }
    wrow += G10_KB * wst;
    srow += G10_KB * sst;
    if (more) GWL_STORE(bf ^ 1u);
    lbarrier();
    bf ^= 1u;
  }
#undef GWL_FETCH
#undef GWL_STORE

#pragma unroll
  for (u32 j = 0; j < G10_TT; j++)
#pragma unroll
    for (u32 v = 0; v < 8u; v++) {
      const u32 pj = 16u * j + 2u * v + h;
      if (pj < npp) g10_lds.y[pj][16u * w + c] = acc[j][v];
    }
  lbarrier();
  const u32 blk = w & 1u, wtok = w >> 1, b_idx = (rb >> 5) + blk, nb_eff = eff >> 5;
  for (u32 pj = wtok; pj < npp; pj += 4u) {
    const u32 pid = list[pb + pj];
    const float g = g10_lds.y[pj][32u * blk + l];
    const float u = g10_lds.y[pj][64u + 32u * blk + l];
    const float v = g / (1.0f + __builtin_expf(-g)) * u;
    quant_wave(v, b_idx, MQ + (unsigned long)pid * qstr, nb_eff);
  }
}

/* 14B-2. 1-pass LPT worklist gate/up+SwiGLU+Q8 (TP=64 KB=2, 0x4800 FP16 WMMA, 88v / 16w, uniform npp<=32 skip) */
static LDS union {
  f16 x[2][QF_TP][QF_STR]; /* 18,432 B */
  float y[32u][128u];      /* 16,384 B */
} gwf64_lds __attribute__((aligned(16)));

KERNEL ie_gemm_x8_gul_wl64_f16m(const G u32 *qw0, const G u16 *qs0, const G u8 *X, G u8 *MQ, u32 eff, u32 nb,
                                const G u32 *list, const G u32 *offs, const G u32 *tiles, const G u32 *ntiles,
                                u32 qwn, u32 qsn, u32 xs, u32 qstr, u32 xdiv, u32 kind) {
  const u32 tid_wl = tokid();
  if (tid_wl >= ntiles[0]) return;
  const u32 rb = wgid() * 64u;
  if (rb >= eff) return;
  const u32 e = tiles[2u * tid_wl] & 0x7FFFFFFFu;
  const u32 pb = tiles[2u * tid_wl + 1u];
  const u32 p1 = offs[e + 1u];
  const u32 npp = p1 - pb < QF_TP ? p1 - pb : QF_TP;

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

  const u32 pj = t0 >> 2, bk = (t0 >> 1) & 1u, hf = t0 & 1u;
  const u32 pid_x = list[pb + (pj < npp ? pj : 0u)];
  const G u8 *xp = X + (unsigned long)(pid_x / xdiv) * xs + bk * 32u + hf * 16u;
  const G float *xd = (const G float *)(X + (unsigned long)(pid_x / xdiv) * xs + 32u * nb) + bk;

  u32x4 rq;
  float rd;
#define GWF_FETCH(kb0_)                                                                          \
  do {                                                                                           \
    rq = *(const G u32x4 *)(xp + ((kb0_) << 5));                                                 \
    rd = xd[(kb0_)];                                                                             \
  } while (0)
#define GWF_STORE(bf_)                                                                           \
  do {                                                                                           \
    *(LDSP qf_h16 *)&gwf64_lds.x[bf_][pj][bk * 32u + hf * 16u] = qf_i8x16_to_h16(rq, qf_scale128(rd)); \
  } while (0)

  f8 acc[QF_TT];
#pragma unroll
  for (u32 j = 0u; j < QF_TT; j++) acc[j] = (f8)(0.0f);

  GWF_FETCH(0u);
  GWF_STORE(0u);
  lbarrier();

  u32x4 w0[2], w1[2];
  f16 wd[2];
  {
    const G u32x4 *p = (const G u32x4 *)wrow;
    w0[0] = p[0]; w1[0] = p[1];
    wd[0] = srow[0];
  }

  const int do_hi = (npp > 32u);
  u32 bf = 0u;
  for (u32 kb0 = 0u; kb0 < nb; kb0 += QF_KB) {
    const int more = kb0 + QF_KB < nb;
    const u32 kb_next = more ? (kb0 + QF_KB) : kb0;
    const u32 w_next = more ? (QF_KB * wst) : 0u;
    const u32 s_next = more ? (QF_KB * sst) : 0u;
    GWF_FETCH(kb_next);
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
        const qf_h16 ax0 = *(const LDSP qf_h16 *)&gwf64_lds.x[bf][c][k * 32u];
        acc[0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ax0, bw0, acc[0]);
        __asm__ volatile("" : "+v"(acc[0]));
        const qf_h16 ax1 = *(const LDSP qf_h16 *)&gwf64_lds.x[bf][16u + c][k * 32u];
        acc[1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ax1, bw0, acc[1]);
        __asm__ volatile("" : "+v"(acc[1]));
        if (do_hi) {
          const qf_h16 ax2 = *(const LDSP qf_h16 *)&gwf64_lds.x[bf][32u + c][k * 32u];
          acc[2] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ax2, bw0, acc[2]);
          __asm__ volatile("" : "+v"(acc[2]));
          const qf_h16 ax3 = *(const LDSP qf_h16 *)&gwf64_lds.x[bf][48u + c][k * 32u];
          acc[3] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ax3, bw0, acc[3]);
          __asm__ volatile("" : "+v"(acc[3]));
        }
      }
      {
        const qf_h16 bw1 = qf_i8x16_to_h16(w1[sc], wdk);
        const qf_h16 ax0 = *(const LDSP qf_h16 *)&gwf64_lds.x[bf][c][k * 32u + 16u];
        acc[0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ax0, bw1, acc[0]);
        __asm__ volatile("" : "+v"(acc[0]));
        const qf_h16 ax1 = *(const LDSP qf_h16 *)&gwf64_lds.x[bf][16u + c][k * 32u + 16u];
        acc[1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ax1, bw1, acc[1]);
        __asm__ volatile("" : "+v"(acc[1]));
        if (do_hi) {
          const qf_h16 ax2 = *(const LDSP qf_h16 *)&gwf64_lds.x[bf][32u + c][k * 32u + 16u];
          acc[2] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ax2, bw1, acc[2]);
          __asm__ volatile("" : "+v"(acc[2]));
          const qf_h16 ax3 = *(const LDSP qf_h16 *)&gwf64_lds.x[bf][48u + c][k * 32u + 16u];
          acc[3] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ax3, bw1, acc[3]);
          __asm__ volatile("" : "+v"(acc[3]));
        }
      }
    }
    wrow += QF_KB * wst;
    srow += QF_KB * sst;
    if (more) GWF_STORE(bf ^ 1u);
    lbarrier();
    bf ^= 1u;
  }
#undef GWF_FETCH
#undef GWF_STORE

  const u32 blk = w & 1u, wtok = w >> 1, b_idx = (rb >> 5) + blk, nb_eff = eff >> 5;
  const u32 n0 = npp < 32u ? npp : 32u;
#pragma unroll
  for (u32 j = 0u; j < 2u; j++)
#pragma unroll
    for (u32 v = 0u; v < 8u; v++) {
      const u32 pj_o = 16u * j + 2u * v + h;
      if (pj_o < n0) gwf64_lds.y[pj_o][16u * w + c] = acc[j][v];
    }
  lbarrier();
  for (u32 pj_o = wtok; pj_o < n0; pj_o += 4u) {
    const u32 pid = list[pb + pj_o];
    const float g = gwf64_lds.y[pj_o][32u * blk + l];
    const float u = gwf64_lds.y[pj_o][64u + 32u * blk + l];
    const float v = g / (1.0f + __builtin_expf(-g)) * u;
    quant_wave(v, b_idx, MQ + (unsigned long)pid * qstr, nb_eff);
  }
  if (npp > 32u) {
    const u32 n1 = npp - 32u;
    lbarrier();
#pragma unroll
    for (u32 j = 0u; j < 2u; j++)
#pragma unroll
      for (u32 v = 0u; v < 8u; v++) {
        const u32 pj_o = 16u * j + 2u * v + h;
        if (pj_o < n1) gwf64_lds.y[pj_o][16u * w + c] = acc[2u + j][v];
      }
    lbarrier();
    for (u32 pj_o = wtok; pj_o < n1; pj_o += 4u) {
      const u32 pid = list[pb + 32u + pj_o];
      const float g = gwf64_lds.y[pj_o][32u * blk + l];
      const float u = gwf64_lds.y[pj_o][64u + 32u * blk + l];
      const float v = g / (1.0f + __builtin_expf(-g)) * u;
      quant_wave(v, b_idx, MQ + (unsigned long)pid * qstr, nb_eff);
    }
  }
}

/* 14C. Fused shared-expert output init + L2-pinned LPT worklist atomic-scatter MoE down_proj */
KERNEL ie_shexp_init_f4(G float *out, const G float *res, const G float *sg_vec,
                        u32 n, u32 os, u32 rs) {
  const u32 j4 = (wgid() * NT + tid()) << 2u;
  if (j4 >= n) return;
  const u32 tok = tokid();
  G float *ot = (G float *)((G u8 *)out + (unsigned long)tok * os);
  if (res) {
    const G f32x4 *rp = (const G f32x4 *)((const G u8 *)res + (unsigned long)tok * rs + (unsigned long)j4 * 4u);
    const f32x4 rv = __builtin_nontemporal_load(rp);
    const f32x4 ov = sg_vec ? (rv * sg_vec[tok]) : rv;
    *(G f32x4 *)(ot + j4) = ov;
  } else {
    *(G f32x4 *)(ot + j4) = (f32x4)(0.0f);
  }
}

static LDS union {
  f16 x[2][QF_TP][QF_STR]; /* 18,432 B */
  float y[32u][144u];      /* 18,432 B (stride 144 % 32 == 16 -> 0 bank conflicts!) */
} atf_lds __attribute__((aligned(16)));

KERNEL ie_gemm_x8_atf32_f16m(const G u32 *qw0, const G u16 *qs0, const G u8 *X, G u8 *out_buf, u32 rows, u32 nb,
                             const G u32 *list, const G u32 *offs, const G u32 *tiles, const G u32 *ntiles,
                             const G u32 *route, u32 rts, u32 K, u32 qwn, u32 qsn, u32 xs, u32 os,
                             u32 xdiv, u32 kind) {
  const u32 tid_wl = wgid();
  if (tid_wl >= ntiles[0]) return;
  const u32 rb = tokid() * 128u;
  if (rb >= rows) return;
  const u32 e = tiles[2u * tid_wl] & 0x7FFFFFFFu;
  const u32 pb = tiles[2u * tid_wl + 1u];
  const u32 p1 = offs[e + 1u];
  const u32 npp = p1 - pb < QF_TP ? p1 - pb : QF_TP;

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

  const u32 pj = t0 >> 2, bk = (t0 >> 1) & 1u, hf = t0 & 1u;
  const u32 pid_x = list[pb + (pj < npp ? pj : 0u)];
  const G u8 *xp = X + (unsigned long)(pid_x / xdiv) * xs + bk * 32u + hf * 16u;
  const G float *xd = (const G float *)(X + (unsigned long)(pid_x / xdiv) * xs + 32u * nb) + bk;

  u32x4 rq;
  float rd;
#define ATF_FETCH(kb0_)                                                                          \
  do {                                                                                           \
    rq = *(const G u32x4 *)(xp + ((kb0_) << 5));                                                 \
    rd = xd[(kb0_)];                                                                             \
  } while (0)
#define ATF_STORE(bf_)                                                                           \
  do {                                                                                           \
    *(LDSP qf_h16 *)&atf_lds.x[bf_][pj][bk * 32u + hf * 16u] = qf_i8x16_to_h16(rq, qf_scale128(rd)); \
  } while (0)

  f8 acc[QF_TT];
#pragma unroll
  for (u32 j = 0u; j < QF_TT; j++) acc[j] = (f8)(0.0f);

  ATF_FETCH(0u);
  ATF_STORE(0u);
  lbarrier();

  u32x4 w0[2], w1[2];
  f16 wd[2];
  {
    const G u32x4 *p = (const G u32x4 *)wrow;
    w0[0] = p[0]; w1[0] = p[1];
    wd[0] = srow[0];
  }

  const int do_hi = (npp > 32u);
  u32 bf = 0u;
  for (u32 kb0 = 0u; kb0 < nb; kb0 += QF_KB) {
    const int more = kb0 + QF_KB < nb;
    const u32 kb_next = more ? (kb0 + QF_KB) : kb0;
    const u32 w_next = more ? (QF_KB * wst) : 0u;
    const u32 s_next = more ? (QF_KB * sst) : 0u;
    ATF_FETCH(kb_next);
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
          const qf_h16 ax0 = *(const LDSP qf_h16 *)&atf_lds.x[bf][c][k * 32u];
          acc[0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ax0, bw0, acc[0]);
          __asm__ volatile("" : "+v"(acc[0]));
          const qf_h16 ax1 = *(const LDSP qf_h16 *)&atf_lds.x[bf][16u + c][k * 32u];
          acc[1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ax1, bw0, acc[1]);
          __asm__ volatile("" : "+v"(acc[1]));
          if (do_hi) {
            const qf_h16 ax2 = *(const LDSP qf_h16 *)&atf_lds.x[bf][32u + c][k * 32u];
            acc[2] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ax2, bw0, acc[2]);
            __asm__ volatile("" : "+v"(acc[2]));
            const qf_h16 ax3 = *(const LDSP qf_h16 *)&atf_lds.x[bf][48u + c][k * 32u];
            acc[3] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ax3, bw0, acc[3]);
            __asm__ volatile("" : "+v"(acc[3]));
          }
        }
        {
          const qf_h16 bw1 = qf_i8x16_to_h16(w1[sc], wdk);
          const qf_h16 ax0 = *(const LDSP qf_h16 *)&atf_lds.x[bf][c][k * 32u + 16u];
          acc[0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ax0, bw1, acc[0]);
          __asm__ volatile("" : "+v"(acc[0]));
          const qf_h16 ax1 = *(const LDSP qf_h16 *)&atf_lds.x[bf][16u + c][k * 32u + 16u];
          acc[1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ax1, bw1, acc[1]);
          __asm__ volatile("" : "+v"(acc[1]));
          if (do_hi) {
            const qf_h16 ax2 = *(const LDSP qf_h16 *)&atf_lds.x[bf][32u + c][k * 32u + 16u];
            acc[2] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ax2, bw1, acc[2]);
            __asm__ volatile("" : "+v"(acc[2]));
            const qf_h16 ax3 = *(const LDSP qf_h16 *)&atf_lds.x[bf][48u + c][k * 32u + 16u];
            acc[3] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ax3, bw1, acc[3]);
            __asm__ volatile("" : "+v"(acc[3]));
          }
        }
      }
      wrow += QF_KB * wst;
      srow += QF_KB * sst;
    }
    if (more) ATF_STORE(bf ^ 1u);
    lbarrier();
    bf ^= 1u;
  }
#undef ATF_FETCH
#undef ATF_STORE

  const u32 c0 = e & 3u;
#pragma unroll
  for (u32 half = 0u; half < 2u; half++) {
    const u32 h0 = half * 32u;
    if (h0 >= npp) break;
    const u32 nh = (npp - h0 < 32u) ? (npp - h0) : 32u;
    if (half > 0u) lbarrier();
#pragma unroll
    for (u32 j = 0u; j < 2u; j++)
#pragma unroll
      for (u32 v = 0u; v < 8u; v++) {
        const u32 pj_o = 16u * j + 2u * v + h;
        if (pj_o < nh) atf_lds.y[pj_o][16u * w + c] = acc[2u * half + j][v];
      }
    lbarrier();
    u32 stag = e & 7u;
    if (stag >= nh) stag = 0u;
    for (u32 tk_i = w; tk_i < nh; tk_i += 8u) {
      u32 tk = tk_i + stag;
      if (tk >= nh) tk -= nh;
      const u32 pid = (u32)__builtin_amdgcn_readfirstlane((int)list[pb + h0 + tk]);
      const u32 tok = (K == 8u) ? (pid >> 3u) : (pid / K);
      const u32 ch = (K == 8u) ? (pid & 7u) : (pid - tok * K);
      const G float *rw_p = (const G float *)((const G u8 *)route + (unsigned long)tok * rts) + K;
      const float rw_val = rw_p[ch];
      G float *otok = (G float *)(out_buf + (unsigned long)tok * os);
      const LDSP float *src = atf_lds.y[tk];
#pragma unroll
      for (u32 ci = 0u; ci < 4u; ci++) {
        const u32 cc_i = (ci + c0) & 3u;
        const u32 r_loc = (cc_i << 5u) + l;
        const u32 r_out = rb + r_loc;
        if (r_out < rows) {
          __builtin_amdgcn_global_atomic_fadd_f32(otok + r_out, src[r_loc] * rw_val);
        }
      }
    }
  }
}
#endif
#if defined(__GFX11__) && !defined(X8_SFX)
/* === Patch 15A: Q8_0 Dense GEMM Compute Breakthrough (Coalesced W+X XOR-LDS + Ping-Pong FP16/IU8) === */

/* 15A-1 (IE_Q8W_V4=1): ie_gemm_q8w_128x64_v4[_nt] (0-ULP BITWISE EXACT iu8, coalesced 128B W+X) */
static LDS union {
  struct {
    u32x4 wq[128u][8u]; /* 16,384 B: W[r][c ^ (r & 7)] */
    u32x4 xq[64u][8u];  /*  8,192 B: X[t][c ^ (t & 7)] */
    float ws[4u][128u]; /*  2,048 B: W scales [k][r] */
    float xd[4u][64u];  /*  1,024 B: X scales [k][t_perm] */
  } s;                  /* 27,648 B (<= 32 KB -> 2 WGs/CU) */
  float y[32u][128u];   /* 16,384 B */
} q15a_lds __attribute__((aligned(16)));

static inline __attribute__((always_inline)) void q15a_128x64_body(
    const G u32 *qw, const G f16 *qs, const G u8 *xq, G float *y, u32 rows, u32 nb,
    const G float *bias, const G float *res, u32 T, u32 xs, u32 ys, u32 rs, const int nt_y) {
  const u32 n_tx = (T + 63u) >> 6u;
  const u32 n_ry = (rows + 127u) >> 7u;
  u32 tx = wgid(), ry = tokid();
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
  const u32 p0 = tx * 64u, rb = ry * 128u;
  if (p0 >= T || rb >= rows) return;
  const u32 npp = T - p0 < 64u ? T - p0 : 64u;
  const u32 t0 = tid(), w = t0 >> 5u, l = lane(), h = l >> 4u, c = l & 15u;

  const u32 wr_base = t0 >> 3u, wc = t0 & 7u;
  const unsigned long nb32 = (unsigned long)nb * 32u;
  const G u8 *wp[4];
#pragma unroll
  for (u32 s = 0u; s < 4u; s++) {
    const u32 r_g = rb + wr_base + 32u * s;
    const u32 rr = r_g < rows ? r_g : rows - 1u;
    wp[s] = (const G u8 *)qw + (unsigned long)rr * nb32 + wc * 16u;
  }
  const u32 has_ws = t0 < 128u;
  const u32 ws_rg = rb + (t0 & 127u);
  const G f16 *wsp = qs + (unsigned long)(ws_rg < rows ? ws_rg : rows - 1u) * nb;

  const u32 pj0 = wr_base, pj1 = wr_base + 32u;
  const G u8 *xp0 = xq + (unsigned long)(p0 + (pj0 < npp ? pj0 : 0u)) * xs + wc * 16u;
  const G u8 *xp1 = xq + (unsigned long)(p0 + (pj1 < npp ? pj1 : 0u)) * xs + wc * 16u;
  const u32 dk = t0 >> 6u, dj = t0 & 63u, dm = dj & 15u;
  const u32 ld = (dj & ~15u) + (dm & 1u) * 8u + (dm >> 1u);
  const G float *xdp = (const G float *)(xq + (unsigned long)(p0 + (dj < npp ? dj : 0u)) * xs + 32u * nb) + dk;

  u32x4 rw[4], rx0, rx1;
  q6_h4 rws = (q6_h4){(f16)0.0f, (f16)0.0f, (f16)0.0f, (f16)0.0f};
  float rxd;

#define Q15A_FETCH(kb0_)                                                                          \
  do {                                                                                            \
    const u32 _bo = (kb0_) << 5u;                                                                 \
    _Pragma("unroll") for (u32 s = 0u; s < 4u; s++) rw[s] = *(const G u32x4 *)(wp[s] + _bo);      \
    rx0 = *(const G u32x4 *)(xp0 + _bo);                                                          \
    rx1 = *(const G u32x4 *)(xp1 + _bo);                                                          \
    if (has_ws) rws = *(const G q6_h4 *)(wsp + (kb0_));                                           \
    rxd = xdp[(kb0_)];                                                                            \
  } while (0)

#define Q15A_STORE()                                                                              \
  do {                                                                                            \
    const u32 _swz = wc ^ (wr_base & 7u);                                                         \
    _Pragma("unroll") for (u32 s = 0u; s < 4u; s++) q15a_lds.s.wq[wr_base + 32u * s][_swz] = rw[s]; \
    q15a_lds.s.xq[wr_base][_swz] = rx0;                                                           \
    q15a_lds.s.xq[wr_base + 32u][_swz] = rx1;                                                     \
    if (has_ws) {                                                                                 \
      q15a_lds.s.ws[0][t0] = (float)rws[0];                                                       \
      q15a_lds.s.ws[1][t0] = (float)rws[1];                                                       \
      q15a_lds.s.ws[2][t0] = (float)rws[2];                                                       \
      q15a_lds.s.ws[3][t0] = (float)rws[3];                                                       \
    }                                                                                             \
    q15a_lds.s.xd[dk][ld] = rxd;                                                                  \
  } while (0)

  v8i x8z = (v8i)(0);
  __asm__ volatile("" : "+v"(x8z));
  float acc[2][2][8];
#pragma unroll
  for (u32 m = 0u; m < 2u; m++)
#pragma unroll
    for (u32 n = 0u; n < 2u; n++)
#pragma unroll
      for (u32 v = 0u; v < 8u; v++) acc[m][n][v] = 0.0f;

  Q15A_FETCH(0u);
  Q15A_STORE();
  lbarrier();

  const u32 wm = w >> 1u, wn = w & 1u;
  const u32 rm0 = wm * 32u + c, rm1 = rm0 + 16u;
  const u32 tn0 = wn * 32u + c, tn1 = tn0 + 16u;
  const u32 c7 = c & 7u;

  for (u32 kb0 = 0u; kb0 < nb; kb0 += 4u) {
    const int more = (kb0 + 4u < nb);
    if (more) Q15A_FETCH(kb0 + 4u);

    __builtin_amdgcn_s_setprio(1);
#pragma clang loop unroll(disable)
    for (u32 k = 0u; k < 4u; k++) {
      const u32 k0 = (k << 1u) ^ c7;
      const u32 k1 = ((k << 1u) | 1u) ^ c7;
      const x8_v4i w0_m0 = __builtin_bit_cast(x8_v4i, q15a_lds.s.wq[rm0][k0]);
      const x8_v4i w0_m1 = __builtin_bit_cast(x8_v4i, q15a_lds.s.wq[rm1][k0]);
      const x8_v4i w1_m0 = __builtin_bit_cast(x8_v4i, q15a_lds.s.wq[rm0][k1]);
      const x8_v4i w1_m1 = __builtin_bit_cast(x8_v4i, q15a_lds.s.wq[rm1][k1]);
      const float ws_m0 = q15a_lds.s.ws[k][rm0];
      const float ws_m1 = q15a_lds.s.ws[k][rm1];

      x8_v4i a0_n1, a1_n1;
      {
        const x8_v4i a0 = __builtin_bit_cast(x8_v4i, q15a_lds.s.xq[tn0][k0]);
        const x8_v4i a1 = __builtin_bit_cast(x8_v4i, q15a_lds.s.xq[tn0][k1]);
        const LDSP f32x4 *dp = (const LDSP f32x4 *)(&q15a_lds.s.xd[k][wn * 32u + 8u * h]);
        const f32x4 d0 = dp[0], d1 = dp[1];
        v8i c0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0, true, w0_m0, x8z, false);
        v8i c1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0, true, w0_m1, x8z, false);
        c0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1, true, w1_m0, c0, false);
        c1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1, true, w1_m1, c1, false);
        __asm__ volatile("" : "+v"(c0), "+v"(c1));
        /* Prefetch Pair 1 X tiles during Pair 0 cvt+mul+fma -> 0 LDS stall on Pair 1! */
        a0_n1 = __builtin_bit_cast(x8_v4i, q15a_lds.s.xq[tn1][k0]);
        a1_n1 = __builtin_bit_cast(x8_v4i, q15a_lds.s.xq[tn1][k1]);
        {
          float w0a = ws_m0, w0b = ws_m0;
          __asm__ volatile("" : "+v"(w0a), "+v"(w0b));
          const float s0 = w0a * d0.x, s1 = w0b * d0.y, s2 = w0a * d0.z, s3 = w0b * d0.w;
          const float s4 = w0a * d1.x, s5 = w0b * d1.y, s6 = w0a * d1.z, s7 = w0b * d1.w;
          acc[0][0][0] += s0 * (float)c0[0]; acc[0][0][1] += s1 * (float)c0[1];
          acc[0][0][2] += s2 * (float)c0[2]; acc[0][0][3] += s3 * (float)c0[3];
          acc[0][0][4] += s4 * (float)c0[4]; acc[0][0][5] += s5 * (float)c0[5];
          acc[0][0][6] += s6 * (float)c0[6]; acc[0][0][7] += s7 * (float)c0[7];
        }
        {
          float w1a = ws_m1, w1b = ws_m1;
          __asm__ volatile("" : "+v"(w1a), "+v"(w1b));
          const float s0 = w1a * d0.x, s1 = w1b * d0.y, s2 = w1a * d0.z, s3 = w1b * d0.w;
          const float s4 = w1a * d1.x, s5 = w1b * d1.y, s6 = w1a * d1.z, s7 = w1b * d1.w;
          acc[1][0][0] += s0 * (float)c1[0]; acc[1][0][1] += s1 * (float)c1[1];
          acc[1][0][2] += s2 * (float)c1[2]; acc[1][0][3] += s3 * (float)c1[3];
          acc[1][0][4] += s4 * (float)c1[4]; acc[1][0][5] += s5 * (float)c1[5];
          acc[1][0][6] += s6 * (float)c1[6]; acc[1][0][7] += s7 * (float)c1[7];
        }
        __asm__ volatile("" : "+v"(acc[0][0][0]), "+v"(acc[1][0][0]));
      }
      {
        const LDSP f32x4 *dp = (const LDSP f32x4 *)(&q15a_lds.s.xd[k][wn * 32u + 16u + 8u * h]);
        const f32x4 d0 = dp[0], d1 = dp[1];
        v8i c0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0_n1, true, w0_m0, x8z, false);
        v8i c1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0_n1, true, w0_m1, x8z, false);
        c0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1_n1, true, w1_m0, c0, false);
        c1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1_n1, true, w1_m1, c1, false);
        __asm__ volatile("" : "+v"(c0), "+v"(c1));
        {
          float w0a = ws_m0, w0b = ws_m0;
          __asm__ volatile("" : "+v"(w0a), "+v"(w0b));
          const float s0 = w0a * d0.x, s1 = w0b * d0.y, s2 = w0a * d0.z, s3 = w0b * d0.w;
          const float s4 = w0a * d1.x, s5 = w0b * d1.y, s6 = w0a * d1.z, s7 = w0b * d1.w;
          acc[0][1][0] += s0 * (float)c0[0]; acc[0][1][1] += s1 * (float)c0[1];
          acc[0][1][2] += s2 * (float)c0[2]; acc[0][1][3] += s3 * (float)c0[3];
          acc[0][1][4] += s4 * (float)c0[4]; acc[0][1][5] += s5 * (float)c0[5];
          acc[0][1][6] += s6 * (float)c0[6]; acc[0][1][7] += s7 * (float)c0[7];
        }
        {
          float w1a = ws_m1, w1b = ws_m1;
          __asm__ volatile("" : "+v"(w1a), "+v"(w1b));
          const float s0 = w1a * d0.x, s1 = w1b * d0.y, s2 = w1a * d0.z, s3 = w1b * d0.w;
          const float s4 = w1a * d1.x, s5 = w1b * d1.y, s6 = w1a * d1.z, s7 = w1b * d1.w;
          acc[1][1][0] += s0 * (float)c1[0]; acc[1][1][1] += s1 * (float)c1[1];
          acc[1][1][2] += s2 * (float)c1[2]; acc[1][1][3] += s3 * (float)c1[3];
          acc[1][1][4] += s4 * (float)c1[4]; acc[1][1][5] += s5 * (float)c1[5];
          acc[1][1][6] += s6 * (float)c1[6]; acc[1][1][7] += s7 * (float)c1[7];
        }
        __asm__ volatile("" : "+v"(acc[0][1][0]), "+v"(acc[1][1][0]));
      }
    }
    __builtin_amdgcn_s_setprio(0);

    if (more) {
      lbarrier();
      Q15A_STORE();
      lbarrier();
    }
  }
#undef Q15A_FETCH
#undef Q15A_STORE

  const u32 r_g0 = rb + rm0, r_g1 = rb + rm1;
  const float bv0 = (bias && r_g0 < rows) ? bias[r_g0] : 0.0f;
  const float bv1 = (bias && r_g1 < rows) ? bias[r_g1] : 0.0f;
  const u32 col_w = (w & 3u) * 32u + l;
  const u32 r_out = rb + col_w;
  const u32 half_w = w >> 2u;

#pragma unroll
  for (u32 hp = 0u; hp < 2u; hp++) {
    const u32 h0 = hp * 32u;
    if (h0 >= npp) break;
    const u32 nh = (npp - h0 < 32u) ? (npp - h0) : 32u;
    lbarrier();
    if (wn == hp) {
#pragma unroll
      for (u32 n = 0u; n < 2u; n++)
#pragma unroll
        for (u32 v = 0u; v < 8u; v++) {
          const u32 pj = 16u * n + 2u * v + h;
          if (pj < nh) {
            q15a_lds.y[pj][rm0] = acc[0][n][v] + bv0;
            q15a_lds.y[pj][rm1] = acc[1][n][v] + bv1;
          }
        }
    }
    lbarrier();
    if (r_out < rows) {
      for (u32 pj = half_w; pj < nh; pj += 2u) {
        const u32 pid = p0 + h0 + pj;
        float val = q15a_lds.y[pj][col_w];
        if (!nt_y && res) val += res[(unsigned long)pid * rs + r_out];
        G float *dst = y + (unsigned long)pid * ys + r_out;
        if (nt_y) __builtin_nontemporal_store(val, dst);
        else *dst = val;
      }
    }
  }
}

KERNEL ie_gemm_q8w_128x64_v4(const G u32 *qw, const G f16 *qs, const G u8 *xq, G float *y, u32 rows, u32 nb,
                             const G float *bias, const G float *res, u32 T, u32 xs, u32 ys, u32 rs) {
  q15a_128x64_body(qw, qs, xq, y, rows, nb, bias, res, T, xs, ys, rs, 0);
}
KERNEL ie_gemm_q8w_128x64_v4_nt(const G u32 *qw, const G f16 *qs, const G u8 *xq, G float *y, u32 rows, u32 nb,
                                const G float *bias, const G float *res, u32 T, u32 xs, u32 ys, u32 rs) {
  q15a_128x64_body(qw, qs, xq, y, rows, nb, bias, res, T, xs, ys, rs, 1);
}

/* 15A-2 (IE_Q8W_V4=2): ie_gemm_q8w_f16c_128x128[_nt] (Coalesced W+X FP16 WMMA, 1x8 wave, ping-pong ax0/ax1) */
static LDS union {
  struct {
    qf_h16 xf[128u][4u]; /* 16,384 B: X_f16[t][kh ^ (t & 3)] */
    u32x4  wq[128u][4u]; /*  8,192 B: W_i8[r][kh ^ (r & 3)] */
    f16    ws[2u][128u]; /*    512 B: W scales * 128 [k][r] */
  } s;                   /* 25,088 B (<= 32 KB -> 2 WGs/CU) */
  float y[32u][128u];    /* 16,384 B */
} q15f_lds __attribute__((aligned(16)));

static inline __attribute__((always_inline)) void q15f_128x128_body(
    const G u32 *qw, const G f16 *qs, const G u8 *xq, G float *y, u32 rows, u32 nb,
    const G float *bias, const G float *res, u32 T, u32 xs, u32 ys, u32 rs, const int nt_y) {
  const u32 n_tx = (T + 127u) >> 7u;
  const u32 n_ry = (rows + 127u) >> 7u;
  u32 tx = wgid(), ry = tokid();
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
  const u32 p0 = tx * 128u, rb = ry * 128u;
  if (p0 >= T || rb >= rows) return;
  const u32 npp = T - p0 < 128u ? T - p0 : 128u;
  const u32 t0 = tid(), w = t0 >> 5u, l = lane(), h = l >> 4u, c = l & 15u;

  const u32 r_loc = t0 >> 2u, col4 = t0 & 3u, bk_c = col4 >> 1u;
  const unsigned long nb32 = (unsigned long)nb * 32u;
  const u32 r_g0 = rb + r_loc, r_g1 = rb + r_loc + 64u;
  const G u8 *wp0 = (const G u8 *)qw + (unsigned long)(r_g0 < rows ? r_g0 : rows - 1u) * nb32 + col4 * 16u;
  const G u8 *wp1 = (const G u8 *)qw + (unsigned long)(r_g1 < rows ? r_g1 : rows - 1u) * nb32 + col4 * 16u;
  const u32 has_ws = t0 < 128u;
  const u32 ws_rg = rb + (t0 & 127u);
  const G f16 *wsp = qs + (unsigned long)(ws_rg < rows ? ws_rg : rows - 1u) * nb;

  const u32 pv0 = p0 + (r_loc < npp ? r_loc : 0u);
  const u32 pv1 = p0 + ((r_loc + 64u) < npp ? (r_loc + 64u) : 0u);
  const G u8 *xp0 = xq + (unsigned long)pv0 * xs + col4 * 16u;
  const G u8 *xp1 = xq + (unsigned long)pv1 * xs + col4 * 16u;
  const G float *xd0 = (const G float *)(xq + (unsigned long)pv0 * xs + 32u * nb) + bk_c;
  const G float *xd1 = (const G float *)(xq + (unsigned long)pv1 * xs + 32u * nb) + bk_c;

  u32x4 rw0, rw1, rx0, rx1;
  qf_h2 rws = (qf_h2){(f16)0.0f, (f16)0.0f};
  float rxd0, rxd1;
#define Q15F_FETCH(kb0_)                                                                          \
  do {                                                                                            \
    const u32 _bo = (kb0_) << 5u;                                                                 \
    rw0 = *(const G u32x4 *)(wp0 + _bo);                                                          \
    rw1 = *(const G u32x4 *)(wp1 + _bo);                                                          \
    rx0 = *(const G u32x4 *)(xp0 + _bo);                                                          \
    rx1 = *(const G u32x4 *)(xp1 + _bo);                                                          \
    if (has_ws) rws = *(const G qf_h2 *)(wsp + (kb0_));                                           \
    rxd0 = xd0[(kb0_)];                                                                           \
    rxd1 = xd1[(kb0_)];                                                                           \
  } while (0)
#define Q15F_STORE()                                                                              \
  do {                                                                                            \
    const u32 _swz = col4 ^ (r_loc & 3u);                                                         \
    q15f_lds.s.wq[r_loc][_swz] = rw0;                                                             \
    q15f_lds.s.wq[r_loc + 64u][_swz] = rw1;                                                       \
    q15f_lds.s.xf[r_loc][_swz] = qf_i8x16_to_h16(rx0, qf_scale128(rxd0));                         \
    q15f_lds.s.xf[r_loc + 64u][_swz] = qf_i8x16_to_h16(rx1, qf_scale128(rxd1));                   \
    if (has_ws) {                                                                                 \
      q15f_lds.s.ws[0][t0] = rws.x * (f16)128.0f;                                                 \
      q15f_lds.s.ws[1][t0] = rws.y * (f16)128.0f;                                                 \
    }                                                                                             \
  } while (0)

  f8 acc[8];
#pragma unroll
  for (u32 j = 0u; j < 8u; j++) acc[j] = (f8)(0.0f);

  Q15F_FETCH(0u);
  Q15F_STORE();
  lbarrier();

  const u32 rm = w * 16u + c;
  const u32 c3 = c & 3u;

  for (u32 kb0 = 0u; kb0 < nb; kb0 += 2u) {
    const int more = (kb0 + 2u < nb);
    if (more) Q15F_FETCH(kb0 + 2u);

    __builtin_amdgcn_s_setprio(1);
#pragma clang loop unroll(disable)
    for (u32 kh = 0u; kh < 4u; kh++) {
      const u32 ksw = kh ^ c3;
      const f16 wdk = q15f_lds.s.ws[kh >> 1u][rm];
      const u32x4 wq_v = q15f_lds.s.wq[rm][ksw];
      qf_h16 ax0 = q15f_lds.s.xf[c][ksw];
      qf_h16 ax1 = q15f_lds.s.xf[16u + c][ksw];
      const qf_h16 bw = qf_i8x16_to_h16(wq_v, wdk);
      __asm__ volatile("" : "+v"(ax0), "+v"(ax1));

      acc[0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ax0, bw, acc[0]);
      __asm__ volatile("" : "+v"(acc[0]));
      ax0 = q15f_lds.s.xf[32u + c][ksw];
      __asm__ volatile("" : "+v"(ax0));

      acc[1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ax1, bw, acc[1]);
      __asm__ volatile("" : "+v"(acc[1]));
      ax1 = q15f_lds.s.xf[48u + c][ksw];
      __asm__ volatile("" : "+v"(ax1));

      acc[2] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ax0, bw, acc[2]);
      __asm__ volatile("" : "+v"(acc[2]));
      ax0 = q15f_lds.s.xf[64u + c][ksw];
      __asm__ volatile("" : "+v"(ax0));

      acc[3] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ax1, bw, acc[3]);
      __asm__ volatile("" : "+v"(acc[3]));
      ax1 = q15f_lds.s.xf[80u + c][ksw];
      __asm__ volatile("" : "+v"(ax1));

      acc[4] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ax0, bw, acc[4]);
      __asm__ volatile("" : "+v"(acc[4]));
      ax0 = q15f_lds.s.xf[96u + c][ksw];
      __asm__ volatile("" : "+v"(ax0));

      acc[5] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ax1, bw, acc[5]);
      __asm__ volatile("" : "+v"(acc[5]));
      ax1 = q15f_lds.s.xf[112u + c][ksw];
      __asm__ volatile("" : "+v"(ax1));

      acc[6] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ax0, bw, acc[6]);
      __asm__ volatile("" : "+v"(acc[6]));
      acc[7] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ax1, bw, acc[7]);
      __asm__ volatile("" : "+v"(acc[7]));
    }
    __builtin_amdgcn_s_setprio(0);

    if (more) {
      lbarrier();
      Q15F_STORE();
      lbarrier();
    }
  }
#undef Q15F_FETCH
#undef Q15F_STORE

  const u32 r_my = rb + rm;
  const float bv = (bias && r_my < rows) ? bias[r_my] : 0.0f;
  const u32 col_w = (w & 3u) * 32u + l;
  const u32 r_out = rb + col_w;
  const u32 half_w = w >> 2u;

#pragma unroll
  for (u32 hp = 0u; hp < 4u; hp++) {
    const u32 h0 = hp * 32u;
    if (h0 >= npp) break;
    const u32 nh = (npp - h0 < 32u) ? (npp - h0) : 32u;
    lbarrier();
#pragma unroll
    for (u32 j = 0u; j < 2u; j++)
#pragma unroll
      for (u32 v = 0u; v < 8u; v++) {
        const u32 pj = 16u * j + 2u * v + h;
        if (pj < nh) q15f_lds.y[pj][rm] = acc[2u * hp + j][v] + bv;
      }
    lbarrier();
    if (r_out < rows) {
      for (u32 pj = half_w; pj < nh; pj += 2u) {
        const u32 pid = p0 + h0 + pj;
        float val = q15f_lds.y[pj][col_w];
        if (!nt_y && res) val += res[(unsigned long)pid * rs + r_out];
        G float *dst = y + (unsigned long)pid * ys + r_out;
        if (nt_y) __builtin_nontemporal_store(val, dst);
        else *dst = val;
      }
    }
  }
}

KERNEL ie_gemm_q8w_f16c_128x128(const G u32 *qw, const G f16 *qs, const G u8 *xq, G float *y, u32 rows, u32 nb,
                                const G float *bias, const G float *res, u32 T, u32 xs, u32 ys, u32 rs) {
  q15f_128x128_body(qw, qs, xq, y, rows, nb, bias, res, T, xs, ys, rs, 0);
}
KERNEL ie_gemm_q8w_f16c_128x128_nt(const G u32 *qw, const G f16 *qs, const G u8 *xq, G float *y, u32 rows, u32 nb,
                                   const G float *bias, const G float *res, u32 T, u32 xs, u32 ys, u32 rs) {
  q15f_128x128_body(qw, qs, xq, y, rows, nb, bias, res, T, xs, ys, rs, 1);
}

/* 15A-3 (IE_Q8W_V4=3): ie_gemm_q8w_128x64_v4p[_nt] (0-ULP iu8, 3 WGs/CU 113v / w=12, XOR-LDS + dual-cc + s_setprio) */
static LDS union {
  struct {
    u32x4 q[2][64u][8u];   /* 16,384 B: double-buffered X[bf][t][c ^ (t & 7)] */
    float d[2][4u][64u];   /*  2,048 B -> 18,432 B = 3 WGs/CU! */
  } s;
  float y[32u][128u];      /* 16,384 B */
} q15p_lds __attribute__((aligned(16)));

static inline __attribute__((always_inline)) void q15p_128x64_body(
    const G u32 *qw, const G f16 *qs, const G u8 *xq, G float *y, u32 rows, u32 nb,
    const G float *bias, const G float *res, u32 T, u32 xs, u32 ys, u32 rs, const int nt_y) {
  const u32 n_tx = (T + 63u) >> 6u;
  const u32 n_ry = (rows + 127u) >> 7u;
  u32 tx = wgid(), ry = tokid();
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
  const u32 p0 = tx * 64u, rb = ry * 128u;
  if (p0 >= T || rb >= rows) return;
  const u32 npp = T - p0 < 64u ? T - p0 : 64u;
  const u32 t0 = tid(), w = t0 >> 5u, l = lane(), h = l >> 4u, c = l & 15u;
  const u32 rw = rb + w * 16u;
  const u32 r_my = rw + c, rr = r_my < rows ? r_my : rows - 1u;
  const G u8 *wrow = (const G u8 *)qw + (unsigned long)rr * nb * 32u;
  const G f16 *srow = qs + (unsigned long)rr * nb;

  const u32 xr_base = t0 >> 3u, xc = t0 & 7u;
  const u32 pj0 = xr_base, pj1 = xr_base + 32u;
  const G u8 *xp0 = xq + (unsigned long)(p0 + (pj0 < npp ? pj0 : 0u)) * xs + xc * 16u;
  const G u8 *xp1 = xq + (unsigned long)(p0 + (pj1 < npp ? pj1 : 0u)) * xs + xc * 16u;
  const u32 dk = t0 >> 6u, dj = t0 & 63u, dm = dj & 15u;
  const u32 ld = (dj & ~15u) + (dm & 1u) * 8u + (dm >> 1u);
  const G float *xdp = (const G float *)(xq + (unsigned long)(p0 + (dj < npp ? dj : 0u)) * xs + 32u * nb) + dk;

  u32x4 rx0, rx1;
  float rd;
#define Q15P_FETCH(kb0_)                                                                          \
  do {                                                                                            \
    const u32 _bo = (kb0_) << 5u;                                                                 \
    rx0 = *(const G u32x4 *)(xp0 + _bo);                                                          \
    rx1 = *(const G u32x4 *)(xp1 + _bo);                                                          \
    rd = xdp[(kb0_)];                                                                             \
  } while (0)
#define Q15P_STORE(bf_)                                                                           \
  do {                                                                                            \
    const u32 _swz = xc ^ (xr_base & 7u);                                                         \
    q15p_lds.s.q[bf_][xr_base][_swz] = rx0;                                                       \
    q15p_lds.s.q[bf_][xr_base + 32u][_swz] = rx1;                                                 \
    q15p_lds.s.d[bf_][dk][ld] = rd;                                                               \
  } while (0)

  v8i x8z = (v8i)(0);
  __asm__ volatile("" : "+v"(x8z));
  float acc[4][8];
#pragma unroll
  for (u32 j = 0u; j < 4u; j++)
#pragma unroll
    for (u32 v = 0u; v < 8u; v++) acc[j][v] = 0.0f;

  Q15P_FETCH(0u);
  Q15P_STORE(0u);
  lbarrier();

  x8_v4i w0c = __builtin_bit_cast(x8_v4i, ((const G u32x4 *)wrow)[0]);
  x8_v4i w1c = __builtin_bit_cast(x8_v4i, ((const G u32x4 *)wrow)[1]);
  float wdc = (float)srow[0];
  const u32 c7 = c & 7u;

  u32 bf = 0u;
  for (u32 kb0 = 0u; kb0 < nb; kb0 += 4u) {
    const int more = (kb0 + 4u < nb);
    const u32 w_next = more ? 128u : 0u;
    const u32 s_next = more ? 4u : 0u;
    if (more) Q15P_FETCH(kb0 + 4u);
    if (rw < rows) {
      __builtin_amdgcn_s_setprio(1);
#pragma clang loop unroll(disable)
      for (u32 k = 0u; k < 4u; k++) {
        const u32 k0 = (k << 1u) ^ c7;
        const u32 k1 = ((k << 1u) | 1u) ^ c7;

        /* Pair 0: j=0,1 with serialized d0/d1 loads (saves 8 VGPRs) */
        {
          v8i c0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(
              true, __builtin_bit_cast(x8_v4i, q15p_lds.s.q[bf][c][k0]), true, w0c, x8z, false);
          v8i c1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(
              true, __builtin_bit_cast(x8_v4i, q15p_lds.s.q[bf][16u + c][k0]), true, w0c, x8z, false);
          __asm__ volatile("" : "+v"(c0), "+v"(c1));
          c0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(
              true, __builtin_bit_cast(x8_v4i, q15p_lds.s.q[bf][c][k1]), true, w1c, c0, false);
          c1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(
              true, __builtin_bit_cast(x8_v4i, q15p_lds.s.q[bf][16u + c][k1]), true, w1c, c1, false);
          __asm__ volatile("" : "+v"(c0), "+v"(c1));

          float wa = wdc, wb = wdc;
          __asm__ volatile("" : "+v"(wa), "+v"(wb));
          {
            const LDSP f32x4 *dp = (const LDSP f32x4 *)(&q15p_lds.s.d[bf][k][8u * h]);
            const f32x4 d0 = dp[0], d1 = dp[1];
            const float s0 = wa * d0.x, s1 = wb * d0.y, s2 = wa * d0.z, s3 = wb * d0.w;
            const float s4 = wa * d1.x, s5 = wb * d1.y, s6 = wa * d1.z, s7 = wb * d1.w;
            acc[0][0] += s0 * (float)c0[0]; acc[0][1] += s1 * (float)c0[1];
            acc[0][2] += s2 * (float)c0[2]; acc[0][3] += s3 * (float)c0[3];
            acc[0][4] += s4 * (float)c0[4]; acc[0][5] += s5 * (float)c0[5];
            acc[0][6] += s6 * (float)c0[6]; acc[0][7] += s7 * (float)c0[7];
            __asm__ volatile("" : "+v"(acc[0][0]), "+v"(acc[0][7]));
          }
          {
            const LDSP f32x4 *dp = (const LDSP f32x4 *)(&q15p_lds.s.d[bf][k][16u + 8u * h]);
            const f32x4 d0 = dp[0], d1 = dp[1];
            const float s0 = wa * d0.x, s1 = wb * d0.y, s2 = wa * d0.z, s3 = wb * d0.w;
            const float s4 = wa * d1.x, s5 = wb * d1.y, s6 = wa * d1.z, s7 = wb * d1.w;
            acc[1][0] += s0 * (float)c1[0]; acc[1][1] += s1 * (float)c1[1];
            acc[1][2] += s2 * (float)c1[2]; acc[1][3] += s3 * (float)c1[3];
            acc[1][4] += s4 * (float)c1[4]; acc[1][5] += s5 * (float)c1[5];
            acc[1][6] += s6 * (float)c1[6]; acc[1][7] += s7 * (float)c1[7];
            __asm__ volatile("" : "+v"(acc[1][0]), "+v"(acc[1][7]));
          }
        }
        /* Pair 1: j=2,3 + overlap next W prefetch immediately as w0c/w1c die -> 113v/w=12! */
        {
          v8i c0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(
              true, __builtin_bit_cast(x8_v4i, q15p_lds.s.q[bf][32u + c][k0]), true, w0c, x8z, false);
          v8i c1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(
              true, __builtin_bit_cast(x8_v4i, q15p_lds.s.q[bf][48u + c][k0]), true, w0c, x8z, false);
          __asm__ volatile("" : "+v"(c0), "+v"(c1));
          const u32 w_off = (k + 1u < 4u) ? ((k + 1u) << 5u) : w_next;
          const u32 s_off = (k + 1u < 4u) ? (k + 1u) : s_next;
          const G u32x4 *pn = (const G u32x4 *)(wrow + w_off);
          w0c = __builtin_bit_cast(x8_v4i, pn[0]);
          c0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(
              true, __builtin_bit_cast(x8_v4i, q15p_lds.s.q[bf][32u + c][k1]), true, w1c, c0, false);
          c1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(
              true, __builtin_bit_cast(x8_v4i, q15p_lds.s.q[bf][48u + c][k1]), true, w1c, c1, false);
          __asm__ volatile("" : "+v"(c0), "+v"(c1));
          w1c = __builtin_bit_cast(x8_v4i, pn[1]);
          const float wdn = (float)srow[s_off];

          float wa = wdc, wb = wdc;
          __asm__ volatile("" : "+v"(wa), "+v"(wb));
          {
            const LDSP f32x4 *dp = (const LDSP f32x4 *)(&q15p_lds.s.d[bf][k][32u + 8u * h]);
            const f32x4 d0 = dp[0], d1 = dp[1];
            const float s0 = wa * d0.x, s1 = wb * d0.y, s2 = wa * d0.z, s3 = wb * d0.w;
            const float s4 = wa * d1.x, s5 = wb * d1.y, s6 = wa * d1.z, s7 = wb * d1.w;
            acc[2][0] += s0 * (float)c0[0]; acc[2][1] += s1 * (float)c0[1];
            acc[2][2] += s2 * (float)c0[2]; acc[2][3] += s3 * (float)c0[3];
            acc[2][4] += s4 * (float)c0[4]; acc[2][5] += s5 * (float)c0[5];
            acc[2][6] += s6 * (float)c0[6]; acc[2][7] += s7 * (float)c0[7];
            __asm__ volatile("" : "+v"(acc[2][0]), "+v"(acc[2][7]));
          }
          {
            const LDSP f32x4 *dp = (const LDSP f32x4 *)(&q15p_lds.s.d[bf][k][48u + 8u * h]);
            const f32x4 d0 = dp[0], d1 = dp[1];
            const float s0 = wa * d0.x, s1 = wb * d0.y, s2 = wa * d0.z, s3 = wb * d0.w;
            const float s4 = wa * d1.x, s5 = wb * d1.y, s6 = wa * d1.z, s7 = wb * d1.w;
            acc[3][0] += s0 * (float)c1[0]; acc[3][1] += s1 * (float)c1[1];
            acc[3][2] += s2 * (float)c1[2]; acc[3][3] += s3 * (float)c1[3];
            acc[3][4] += s4 * (float)c1[4]; acc[3][5] += s5 * (float)c1[5];
            acc[3][6] += s6 * (float)c1[6]; acc[3][7] += s7 * (float)c1[7];
            __asm__ volatile("" : "+v"(acc[3][0]), "+v"(acc[3][7]));
          }
          wdc = wdn;
        }
      }
      __builtin_amdgcn_s_setprio(0);
      wrow += 128u;
      srow += 4u;
    }
    if (more) Q15P_STORE(bf ^ 1u);
    lbarrier();
    bf ^= 1u;
  }
#undef Q15P_FETCH
#undef Q15P_STORE

  const float bv = (bias && r_my < rows) ? bias[r_my] : 0.0f;
  const u32 col_w = (w & 3u) * 32u + l;
  const u32 r_out = rb + col_w;
  const u32 half_w = w >> 2u;
#pragma unroll
  for (u32 hp = 0u; hp < 2u; hp++) {
    const u32 h0 = hp * 32u;
    if (h0 >= npp) break;
    const u32 nh = (npp - h0 < 32u) ? (npp - h0) : 32u;
    if (hp > 0u) lbarrier();
#pragma unroll
    for (u32 j = 0u; j < 2u; j++)
#pragma unroll
      for (u32 v = 0u; v < 8u; v++) {
        const u32 pj = 16u * j + 2u * v + h;
        if (pj < nh) q15p_lds.y[pj][16u * w + c] = acc[2u * hp + j][v] + bv;
      }
    lbarrier();
    if (r_out < rows) {
      for (u32 pj = half_w; pj < nh; pj += 2u) {
        const u32 pid = p0 + h0 + pj;
        float val = q15p_lds.y[pj][col_w];
        if (!nt_y && res) val += res[(unsigned long)pid * rs + r_out];
        G float *dst = y + (unsigned long)pid * ys + r_out;
        if (nt_y) __builtin_nontemporal_store(val, dst);
        else *dst = val;
      }
    }
  }
}

KERNEL ie_gemm_q8w_128x64_v4p(const G u32 *qw, const G f16 *qs, const G u8 *xq, G float *y, u32 rows, u32 nb,
                              const G float *bias, const G float *res, u32 T, u32 xs, u32 ys, u32 rs) {
  q15p_128x64_body(qw, qs, xq, y, rows, nb, bias, res, T, xs, ys, rs, 0);
}
KERNEL ie_gemm_q8w_128x64_v4p_nt(const G u32 *qw, const G f16 *qs, const G u8 *xq, G float *y, u32 rows, u32 nb,
                                 const G float *bias, const G float *res, u32 T, u32 xs, u32 ys, u32 rs) {
  q15p_128x64_body(qw, qs, xq, y, rows, nb, bias, res, T, xs, ys, rs, 1);
}
#endif
#if defined(__GFX11__) && !defined(X8_SFX)
/* === Patch 16A: Short/Mid-Prompt Dense Q8_0 GEMMs (0-ULP BITWISE EXACT iu8, Coalesced 128B W+X) === */

/* 16A-1: ie_gemm_q8w_32x64_v2 (T=17..128: 118v / 16,384 B LDS / w=12 = 3 WGs/CU, coalesced 128B W+X, 2x4 K-slice) */
static LDS union {
  struct {
    u32x4 wq[32u][8u];  /* 4,096 B: W[r][c ^ (r & 7)] */
    u32x4 xq[64u][8u];  /* 8,192 B: X[t][c ^ (t & 7)] */
    float ws[4u][32u];  /*   512 B: W scales [k][r] */
    float xd[4u][64u];  /* 1,024 B: X scales [k][t_perm] */
  } s;                  /* 13,824 B */
  struct {
    float red[2u][3u][2u][8u][32u]; /* 12,288 B: [rw_idx][kw-1][j%2][v][lane] */
    float y[32u][32u];              /*  4,096 B: non-overlapping Y [32 toks x 32 rows] -> 16,384 B! */
  } ep;
} q16s_lds __attribute__((aligned(16)));

KERNEL ie_gemm_q8w_32x64_v2(const G u32 *qw, const G f16 *qs, const G u8 *xq, G float *y, u32 rows, u32 nb,
                            const G float *bias, const G float *res, u32 T, u32 xs, u32 ys, u32 rs) {
  const u32 p0 = wgid() * 64u, rb = tokid() * 32u;
  if (p0 >= T || rb >= rows) return;
  const u32 npp = T - p0 < 64u ? T - p0 : 64u;
  const u32 t0 = tid(), w = t0 >> 5u, l = lane(), h = l >> 4u, c = l & 15u;

  /* Coalesced 128 B full-line W (32 rows x 128 B = 4096 B -> 1 u32x4/thread) */
  const u32 wr_base = t0 >> 3u, wc = t0 & 7u;
  const unsigned long nb32 = (unsigned long)nb * 32u;
  const u32 r_g = rb + wr_base;
  const G u8 *wp = (const G u8 *)qw + (unsigned long)(r_g < rows ? r_g : rows - 1u) * nb32 + wc * 16u;
  const u32 has_ws = t0 < 32u;
  const u32 ws_rg = rb + (t0 & 31u);
  const G f16 *wsp = qs + (unsigned long)(ws_rg < rows ? ws_rg : rows - 1u) * nb;

  /* Coalesced 128 B full-line X (64 toks x 128 B -> 2 u32x4/thread, guarded by npp) */
  const u32 pj0 = wr_base, pj1 = wr_base + 32u;
  const int v_x0 = (pj0 < npp), v_x1 = (pj1 < npp);
  const G u8 *xp0 = xq + (unsigned long)(p0 + (v_x0 ? pj0 : 0u)) * xs + wc * 16u;
  const u32 dk = t0 >> 6u, dj = t0 & 63u, dm = dj & 15u;
  const int v_xd = (dj < npp);
  const u32 ld = (dj & ~15u) + (dm & 1u) * 8u + (dm >> 1u);
  const G float *xdp = (const G float *)(xq + (unsigned long)(p0 + (v_xd ? dj : 0u)) * xs + 32u * nb) + dk;

  u32x4 rw, rx0, rx1;
  q6_h4 rws = (q6_h4){(f16)0.0f, (f16)0.0f, (f16)0.0f, (f16)0.0f};
  float rxd;
#define Q16S_FETCH(kb0_)                                                                          \
  do {                                                                                            \
    const u32 _bo = (kb0_) << 5u;                                                                 \
    rw = *(const G u32x4 *)(wp + _bo);                                                            \
    rx0 = v_x0 ? *(const G u32x4 *)(xp0 + _bo) : (u32x4)(0u);                                     \
    rx1 = v_x1 ? *(const G u32x4 *)(xq + (unsigned long)(p0 + pj1) * xs + wc * 16u + _bo) : (u32x4)(0u); \
    if (has_ws) rws = *(const G q6_h4 *)(wsp + (kb0_));                                           \
    rxd = v_xd ? xdp[(kb0_)] : 0.0f;                                                              \
  } while (0)
#define Q16S_STORE()                                                                              \
  do {                                                                                            \
    const u32 _swz = wc ^ (wr_base & 7u);                                                         \
    q16s_lds.s.wq[wr_base][_swz] = rw;                                                            \
    q16s_lds.s.xq[wr_base][_swz] = rx0;                                                           \
    q16s_lds.s.xq[wr_base + 32u][_swz] = rx1;                                                     \
    if (has_ws) {                                                                                 \
      q16s_lds.s.ws[0][t0] = (float)rws[0];                                                       \
      q16s_lds.s.ws[1][t0] = (float)rws[1];                                                       \
      q16s_lds.s.ws[2][t0] = (float)rws[2];                                                       \
      q16s_lds.s.ws[3][t0] = (float)rws[3];                                                       \
    }                                                                                             \
    q16s_lds.s.xd[dk][ld] = rxd;                                                                  \
  } while (0)

  v8i x8z = (v8i)(0);
  __asm__ volatile("" : "+v"(x8z));
  float acc[4][8];
#pragma unroll
  for (u32 j = 0u; j < 4u; j++)
#pragma unroll
    for (u32 v = 0u; v < 8u; v++) acc[j][v] = 0.0f;

  Q16S_FETCH(0u);
  Q16S_STORE();
  lbarrier();

  const u32 rw_idx = w >> 2u, kw = w & 3u;
  const u32 rm = rw_idx * 16u + c;
  const u32 c7 = c & 7u;
  const u32 k0 = (kw << 1u) ^ c7;
  const u32 k1 = ((kw << 1u) | 1u) ^ c7;

  for (u32 kb0 = 0u; kb0 < nb; kb0 += 4u) {
    const int more = (kb0 + 4u < nb);
    if (more) Q16S_FETCH(kb0 + 4u);

    __builtin_amdgcn_s_setprio(1);
    const float wsc = q16s_lds.s.ws[kw][rm];
    float wa = wsc, wb = wsc;
    __asm__ volatile("" : "+v"(wa), "+v"(wb));

#pragma unroll
    for (u32 ph = 0u; ph < 2u; ph++) {
      const u32 tb = ph * 32u;
      if (tb >= npp) break;
      const x8_v4i w0 = __builtin_bit_cast(x8_v4i, q16s_lds.s.wq[rm][k0]);
      if (tb + 16u < npp) {
        v8i c0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(
            true, __builtin_bit_cast(x8_v4i, q16s_lds.s.xq[tb + c][k0]), true, w0, x8z, false);
        v8i c1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(
            true, __builtin_bit_cast(x8_v4i, q16s_lds.s.xq[tb + 16u + c][k0]), true, w0, x8z, false);
        __asm__ volatile("" : "+v"(c0), "+v"(c1));
        const x8_v4i w1 = __builtin_bit_cast(x8_v4i, q16s_lds.s.wq[rm][k1]);
        c0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(
            true, __builtin_bit_cast(x8_v4i, q16s_lds.s.xq[tb + c][k1]), true, w1, c0, false);
        __asm__ volatile("" : "+v"(c0));
        c1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(
            true, __builtin_bit_cast(x8_v4i, q16s_lds.s.xq[tb + 16u + c][k1]), true, w1, c1, false);
        __asm__ volatile("" : "+v"(c1));
        {
          const LDSP f32x4 *dp = (const LDSP f32x4 *)(&q16s_lds.s.xd[kw][tb + 8u * h]);
          const f32x4 d0 = dp[0], d1 = dp[1];
          const float s0 = wa * d0.x, s1 = wb * d0.y, s2 = wa * d0.z, s3 = wb * d0.w;
          const float s4 = wa * d1.x, s5 = wb * d1.y, s6 = wa * d1.z, s7 = wb * d1.w;
          acc[2u * ph + 0u][0] += s0 * (float)c0[0]; acc[2u * ph + 0u][1] += s1 * (float)c0[1];
          acc[2u * ph + 0u][2] += s2 * (float)c0[2]; acc[2u * ph + 0u][3] += s3 * (float)c0[3];
          acc[2u * ph + 0u][4] += s4 * (float)c0[4]; acc[2u * ph + 0u][5] += s5 * (float)c0[5];
          acc[2u * ph + 0u][6] += s6 * (float)c0[6]; acc[2u * ph + 0u][7] += s7 * (float)c0[7];
          __asm__ volatile("" : "+v"(acc[2u * ph + 0u][0]), "+v"(acc[2u * ph + 0u][7]));
        }
        {
          const LDSP f32x4 *dp = (const LDSP f32x4 *)(&q16s_lds.s.xd[kw][tb + 16u + 8u * h]);
          const f32x4 d0 = dp[0], d1 = dp[1];
          const float s0 = wa * d0.x, s1 = wb * d0.y, s2 = wa * d0.z, s3 = wb * d0.w;
          const float s4 = wa * d1.x, s5 = wb * d1.y, s6 = wa * d1.z, s7 = wb * d1.w;
          acc[2u * ph + 1u][0] += s0 * (float)c1[0]; acc[2u * ph + 1u][1] += s1 * (float)c1[1];
          acc[2u * ph + 1u][2] += s2 * (float)c1[2]; acc[2u * ph + 1u][3] += s3 * (float)c1[3];
          acc[2u * ph + 1u][4] += s4 * (float)c1[4]; acc[2u * ph + 1u][5] += s5 * (float)c1[5];
          acc[2u * ph + 1u][6] += s6 * (float)c1[6]; acc[2u * ph + 1u][7] += s7 * (float)c1[7];
          __asm__ volatile("" : "+v"(acc[2u * ph + 1u][0]), "+v"(acc[2u * ph + 1u][7]));
        }
      } else {
        v8i c0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(
            true, __builtin_bit_cast(x8_v4i, q16s_lds.s.xq[tb + c][k0]), true, w0, x8z, false);
        const x8_v4i w1 = __builtin_bit_cast(x8_v4i, q16s_lds.s.wq[rm][k1]);
        c0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(
            true, __builtin_bit_cast(x8_v4i, q16s_lds.s.xq[tb + c][k1]), true, w1, c0, false);
        const LDSP f32x4 *dp = (const LDSP f32x4 *)(&q16s_lds.s.xd[kw][tb + 8u * h]);
        const f32x4 d0 = dp[0], d1 = dp[1];
        acc[2u * ph + 0u][0] += (wa * d0.x) * (float)c0[0]; acc[2u * ph + 0u][1] += (wb * d0.y) * (float)c0[1];
        acc[2u * ph + 0u][2] += (wa * d0.z) * (float)c0[2]; acc[2u * ph + 0u][3] += (wb * d0.w) * (float)c0[3];
        acc[2u * ph + 0u][4] += (wa * d1.x) * (float)c0[4]; acc[2u * ph + 0u][5] += (wb * d1.y) * (float)c0[5];
        acc[2u * ph + 0u][6] += (wa * d1.z) * (float)c0[6]; acc[2u * ph + 0u][7] += (wb * d1.w) * (float)c0[7];
      }
    }
    __builtin_amdgcn_s_setprio(0);

    if (more) {
      lbarrier();
      Q16S_STORE();
      lbarrier();
    }
  }
#undef Q16S_FETCH
#undef Q16S_STORE

  /* Reduce across kw=0..3 + coalesced 32-float Y store via non-overlapping ep.red + ep.y */
  const u32 r_my = rb + rm;
  const float bv = (bias && r_my < rows) ? bias[r_my] : 0.0f;
  const u32 r_out = rb + l;
#pragma unroll
  for (u32 hp = 0u; hp < 2u; hp++) {
    const u32 h0 = hp * 32u;
    if (h0 >= npp) break;
    const u32 nh = (npp - h0 < 32u) ? (npp - h0) : 32u;
    lbarrier();
    if (kw > 0u) {
#pragma unroll
      for (u32 j = 0u; j < 2u; j++)
#pragma unroll
        for (u32 v = 0u; v < 8u; v++) q16s_lds.ep.red[rw_idx][kw - 1u][j][v][l] = acc[2u * hp + j][v];
    }
    lbarrier();
    if (kw == 0u) {
#pragma unroll
      for (u32 j = 0u; j < 2u; j++)
#pragma unroll
        for (u32 v = 0u; v < 8u; v++) {
          const u32 pj = 16u * j + 2u * v + h;
          if (pj < nh) {
            q16s_lds.ep.y[pj][rm] = acc[2u * hp + j][v] + q16s_lds.ep.red[rw_idx][0][j][v][l]
                                    + q16s_lds.ep.red[rw_idx][1][j][v][l] + q16s_lds.ep.red[rw_idx][2][j][v][l] + bv;
          }
        }
    }
    lbarrier();
    if (r_out < rows) {
      for (u32 pj = w; pj < nh; pj += 8u) {
        const u32 pid = p0 + h0 + pj;
        float val = q16s_lds.ep.y[pj][l];
        if (res) val += res[(unsigned long)pid * rs + r_out];
        y[(unsigned long)pid * ys + r_out] = val;
      }
    }
  }
}

/* 16A-2: ie_gemm_q8w_64x128_v2 (T=65..1023: 162v / 27,648 B LDS / w=9 = 2 WGs/CU, coalesced 128B W+X, 0 K-red) */
static LDS union {
  struct {
    u32x4 wq[64u][8u];   /*  8,192 B: W[r][c ^ (r & 7)] */
    u32x4 xq[128u][8u];  /* 16,384 B: X[t][c ^ (t & 7)] */
    float ws[4u][64u];   /*  1,024 B: W scales [k][r] */
    float xd[4u][128u];  /*  2,048 B: X scales [k][t_perm] */
  } s;                   /* 27,648 B (<= 32 KB -> 2 WGs/CU) */
  float y[64u][64u];     /* 16,384 B: coalesced Y epilogue [64 toks x 64 rows] */
} q16m_lds __attribute__((aligned(16)));

KERNEL ie_gemm_q8w_64x128_v2(const G u32 *qw, const G f16 *qs, const G u8 *xq, G float *y, u32 rows, u32 nb,
                             const G float *bias, const G float *res, u32 T, u32 xs, u32 ys, u32 rs) {
  const u32 n_tx = (T + 127u) >> 7u;
  const u32 n_ry = (rows + 63u) >> 6u;
  u32 tx = wgid(), ry = tokid();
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
  const u32 p0 = tx * 128u, rb = ry * 64u;
  if (p0 >= T || rb >= rows) return;
  const u32 npp = T - p0 < 128u ? T - p0 : 128u;
  const u32 t0 = tid(), w = t0 >> 5u, l = lane(), h = l >> 4u, c = l & 15u;

  /* Coalesced 128 B W (64 rows x 128 B = 8192 B -> 2 u32x4/thread) */
  const u32 r_base = t0 >> 3u, wc = t0 & 7u;
  const unsigned long nb32 = (unsigned long)nb * 32u;
  const u32 rg0 = rb + r_base, rg1 = rb + r_base + 32u;
  const G u8 *wp0 = (const G u8 *)qw + (unsigned long)(rg0 < rows ? rg0 : rows - 1u) * nb32 + wc * 16u;
  const G u8 *wp1 = (const G u8 *)qw + (unsigned long)(rg1 < rows ? rg1 : rows - 1u) * nb32 + wc * 16u;
  const u32 has_ws = t0 < 64u;
  const u32 ws_rg = rb + (t0 & 63u);
  const G f16 *wsp = qs + (unsigned long)(ws_rg < rows ? ws_rg : rows - 1u) * nb;

  /* Coalesced 128 B X (128 toks x 128 B = 16384 B -> 4 u32x4/thread) */
  const G u8 *xp[4];
#pragma unroll
  for (u32 s = 0u; s < 4u; s++) {
    const u32 pj = r_base + 32u * s;
    xp[s] = xq + (unsigned long)(p0 + (pj < npp ? pj : 0u)) * xs + wc * 16u;
  }
  const u32 dk0 = t0 >> 7u, dj = t0 & 127u, dm = dj & 15u;
  const u32 ld = (dj & ~15u) + (dm & 1u) * 8u + (dm >> 1u);
  const G float *xdp = (const G float *)(xq + (unsigned long)(p0 + (dj < npp ? dj : 0u)) * xs + 32u * nb) + dk0;

  u32x4 rw0, rw1, rx[4];
  q6_h4 rws = (q6_h4){(f16)0.0f, (f16)0.0f, (f16)0.0f, (f16)0.0f};
  float rxd0, rxd1;
#define Q16M_FETCH(kb0_)                                                                          \
  do {                                                                                            \
    const u32 _bo = (kb0_) << 5u;                                                                 \
    rw0 = *(const G u32x4 *)(wp0 + _bo);                                                          \
    rw1 = *(const G u32x4 *)(wp1 + _bo);                                                          \
    _Pragma("unroll") for (u32 s = 0u; s < 4u; s++) rx[s] = *(const G u32x4 *)(xp[s] + _bo);      \
    if (has_ws) rws = *(const G q6_h4 *)(wsp + (kb0_));                                           \
    rxd0 = xdp[(kb0_)];                                                                           \
    rxd1 = xdp[(kb0_) + 2u];                                                                      \
  } while (0)
#define Q16M_STORE()                                                                              \
  do {                                                                                            \
    const u32 _swz = wc ^ (r_base & 7u);                                                          \
    q16m_lds.s.wq[r_base][_swz] = rw0;                                                            \
    q16m_lds.s.wq[r_base + 32u][_swz] = rw1;                                                      \
    _Pragma("unroll") for (u32 s = 0u; s < 4u; s++) q16m_lds.s.xq[r_base + 32u * s][_swz] = rx[s]; \
    if (has_ws) {                                                                                 \
      q16m_lds.s.ws[0][t0] = (float)rws[0];                                                       \
      q16m_lds.s.ws[1][t0] = (float)rws[1];                                                       \
      q16m_lds.s.ws[2][t0] = (float)rws[2];                                                       \
      q16m_lds.s.ws[3][t0] = (float)rws[3];                                                       \
    }                                                                                             \
    q16m_lds.s.xd[dk0][ld] = rxd0;                                                                \
    q16m_lds.s.xd[dk0 + 2u][ld] = rxd1;                                                           \
  } while (0)

  v8i x8z = (v8i)(0);
  __asm__ volatile("" : "+v"(x8z));
  float acc[2][2][8];
#pragma unroll
  for (u32 m = 0u; m < 2u; m++)
#pragma unroll
    for (u32 n = 0u; n < 2u; n++)
#pragma unroll
      for (u32 v = 0u; v < 8u; v++) acc[m][n][v] = 0.0f;

  Q16M_FETCH(0u);
  Q16M_STORE();
  lbarrier();

  /* 2x4 wave layout: wm in 0..1 (32 rows/wave), wn in 0..3 (32 toks/wave) -> ZERO K-reduction! */
  const u32 wm = w >> 2u, wn = w & 3u;
  const u32 rm0 = wm * 32u + c, rm1 = rm0 + 16u;
  const u32 tn0 = wn * 32u + c, tn1 = tn0 + 16u;
  const u32 c7 = c & 7u;

  for (u32 kb0 = 0u; kb0 < nb; kb0 += 4u) {
    const int more = (kb0 + 4u < nb);
    if (more) Q16M_FETCH(kb0 + 4u);

    __builtin_amdgcn_s_setprio(1);
#pragma clang loop unroll(disable)
    for (u32 k = 0u; k < 4u; k++) {
      const u32 k0 = (k << 1u) ^ c7;
      const u32 k1 = ((k << 1u) | 1u) ^ c7;
      const x8_v4i w0_m0 = __builtin_bit_cast(x8_v4i, q16m_lds.s.wq[rm0][k0]);
      const x8_v4i w0_m1 = __builtin_bit_cast(x8_v4i, q16m_lds.s.wq[rm1][k0]);
      const x8_v4i w1_m0 = __builtin_bit_cast(x8_v4i, q16m_lds.s.wq[rm0][k1]);
      const x8_v4i w1_m1 = __builtin_bit_cast(x8_v4i, q16m_lds.s.wq[rm1][k1]);
      const float ws_m0 = q16m_lds.s.ws[k][rm0];
      const float ws_m1 = q16m_lds.s.ws[k][rm1];

      x8_v4i a0_n1, a1_n1;
      {
        const x8_v4i a0 = __builtin_bit_cast(x8_v4i, q16m_lds.s.xq[tn0][k0]);
        const x8_v4i a1 = __builtin_bit_cast(x8_v4i, q16m_lds.s.xq[tn0][k1]);
        const LDSP f32x4 *dp = (const LDSP f32x4 *)(&q16m_lds.s.xd[k][wn * 32u + 8u * h]);
        const f32x4 d0 = dp[0], d1 = dp[1];
        v8i c0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0, true, w0_m0, x8z, false);
        v8i c1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0, true, w0_m1, x8z, false);
        c0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1, true, w1_m0, c0, false);
        c1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1, true, w1_m1, c1, false);
        __asm__ volatile("" : "+v"(c0), "+v"(c1));
        a0_n1 = __builtin_bit_cast(x8_v4i, q16m_lds.s.xq[tn1][k0]);
        a1_n1 = __builtin_bit_cast(x8_v4i, q16m_lds.s.xq[tn1][k1]);
        {
          float w0a = ws_m0, w0b = ws_m0;
          __asm__ volatile("" : "+v"(w0a), "+v"(w0b));
          const float s0 = w0a * d0.x, s1 = w0b * d0.y, s2 = w0a * d0.z, s3 = w0b * d0.w;
          const float s4 = w0a * d1.x, s5 = w0b * d1.y, s6 = w0a * d1.z, s7 = w0b * d1.w;
          acc[0][0][0] += s0 * (float)c0[0]; acc[0][0][1] += s1 * (float)c0[1];
          acc[0][0][2] += s2 * (float)c0[2]; acc[0][0][3] += s3 * (float)c0[3];
          acc[0][0][4] += s4 * (float)c0[4]; acc[0][0][5] += s5 * (float)c0[5];
          acc[0][0][6] += s6 * (float)c0[6]; acc[0][0][7] += s7 * (float)c0[7];
        }
        {
          float w1a = ws_m1, w1b = ws_m1;
          __asm__ volatile("" : "+v"(w1a), "+v"(w1b));
          const float s0 = w1a * d0.x, s1 = w1b * d0.y, s2 = w1a * d0.z, s3 = w1b * d0.w;
          const float s4 = w1a * d1.x, s5 = w1b * d1.y, s6 = w1a * d1.z, s7 = w1b * d1.w;
          acc[1][0][0] += s0 * (float)c1[0]; acc[1][0][1] += s1 * (float)c1[1];
          acc[1][0][2] += s2 * (float)c1[2]; acc[1][0][3] += s3 * (float)c1[3];
          acc[1][0][4] += s4 * (float)c1[4]; acc[1][0][5] += s5 * (float)c1[5];
          acc[1][0][6] += s6 * (float)c1[6]; acc[1][0][7] += s7 * (float)c1[7];
        }
        __asm__ volatile("" : "+v"(acc[0][0][0]), "+v"(acc[1][0][0]));
      }
      {
        const LDSP f32x4 *dp = (const LDSP f32x4 *)(&q16m_lds.s.xd[k][wn * 32u + 16u + 8u * h]);
        const f32x4 d0 = dp[0], d1 = dp[1];
        v8i c0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0_n1, true, w0_m0, x8z, false);
        v8i c1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0_n1, true, w0_m1, x8z, false);
        c0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1_n1, true, w1_m0, c0, false);
        c1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1_n1, true, w1_m1, c1, false);
        __asm__ volatile("" : "+v"(c0), "+v"(c1));
        {
          float w0a = ws_m0, w0b = ws_m0;
          __asm__ volatile("" : "+v"(w0a), "+v"(w0b));
          const float s0 = w0a * d0.x, s1 = w0b * d0.y, s2 = w0a * d0.z, s3 = w0b * d0.w;
          const float s4 = w0a * d1.x, s5 = w0b * d1.y, s6 = w0a * d1.z, s7 = w0b * d1.w;
          acc[0][1][0] += s0 * (float)c0[0]; acc[0][1][1] += s1 * (float)c0[1];
          acc[0][1][2] += s2 * (float)c0[2]; acc[0][1][3] += s3 * (float)c0[3];
          acc[0][1][4] += s4 * (float)c0[4]; acc[0][1][5] += s5 * (float)c0[5];
          acc[0][1][6] += s6 * (float)c0[6]; acc[0][1][7] += s7 * (float)c0[7];
        }
        {
          float w1a = ws_m1, w1b = ws_m1;
          __asm__ volatile("" : "+v"(w1a), "+v"(w1b));
          const float s0 = w1a * d0.x, s1 = w1b * d0.y, s2 = w1a * d0.z, s3 = w1b * d0.w;
          const float s4 = w1a * d1.x, s5 = w1b * d1.y, s6 = w1a * d1.z, s7 = w1b * d1.w;
          acc[1][1][0] += s0 * (float)c1[0]; acc[1][1][1] += s1 * (float)c1[1];
          acc[1][1][2] += s2 * (float)c1[2]; acc[1][1][3] += s3 * (float)c1[3];
          acc[1][1][4] += s4 * (float)c1[4]; acc[1][1][5] += s5 * (float)c1[5];
          acc[1][1][6] += s6 * (float)c1[6]; acc[1][1][7] += s7 * (float)c1[7];
        }
        __asm__ volatile("" : "+v"(acc[0][1][0]), "+v"(acc[1][1][0]));
      }
    }
    __builtin_amdgcn_s_setprio(0);

    if (more) {
      lbarrier();
      Q16M_STORE();
      lbarrier();
    }
  }
#undef Q16M_FETCH
#undef Q16M_STORE

  const u32 r_g0 = rb + rm0, r_g1 = rb + rm1;
  const float bv0 = (bias && r_g0 < rows) ? bias[r_g0] : 0.0f;
  const float bv1 = (bias && r_g1 < rows) ? bias[r_g1] : 0.0f;
  const u32 col_w = (w & 1u) * 32u + l;
  const u32 r_out = rb + col_w;
  const u32 row_w = w >> 1u;

#pragma unroll
  for (u32 hp = 0u; hp < 2u; hp++) {
    const u32 h0 = hp * 64u;
    if (h0 >= npp) break;
    const u32 nh = (npp - h0 < 64u) ? (npp - h0) : 64u;
    lbarrier();
    if ((wn >> 1u) == hp) {
      const u32 t_off = (wn & 1u) * 32u;
#pragma unroll
      for (u32 n = 0u; n < 2u; n++)
#pragma unroll
        for (u32 v = 0u; v < 8u; v++) {
          const u32 pj = t_off + 16u * n + 2u * v + h;
          if (pj < nh) {
            q16m_lds.y[pj][rm0] = acc[0][n][v] + bv0;
            q16m_lds.y[pj][rm1] = acc[1][n][v] + bv1;
          }
        }
    }
    lbarrier();
    if (r_out < rows) {
      for (u32 pj = row_w; pj < nh; pj += 4u) {
        const u32 pid = p0 + h0 + pj;
        float val = q16m_lds.y[pj][col_w];
        if (res) val += res[(unsigned long)pid * rs + r_out];
        y[(unsigned long)pid * ys + r_out] = val;
      }
    }
  }
}
#endif
#if defined(__GFX11__) && !defined(X8_SFX)
/* === Patch 17A/17B: DIRECT-W Q8W + LPT MoE Down-Proj + GUL v2 === */

static inline __attribute__((always_inline)) void p17_setprio(int p) {
#if !defined(IE_CPU_SIM)
  if (p) __builtin_amdgcn_s_setprio(1);
  else   __builtin_amdgcn_s_setprio(0);
#else
  (void)p;
#endif
}

static inline __attribute__((always_inline)) float p17_rcpf(float x) {
#if defined(IE_CPU_SIM)
  return 1.0f / x;
#else
  const float r = __builtin_amdgcn_rcpf(x);
  return r * (2.0f - x * r);
#endif
}

static inline __attribute__((always_inline)) float p17_fast_silu(float g) {
  const float gc = __builtin_fminf(__builtin_fmaxf(g, -88.0f), 88.0f);
#if defined(IE_CPU_SIM)
  return g / (1.0f + __builtin_expf(-gc));
#else
  const float den = 1.0f + __builtin_exp2f(-gc * 1.4426950408889634f);
  return g * p17_rcpf(den);
#endif
}

/* -------------------------------------------------------------------------
 * 17A-1: ie_gemm_q8w_128x128_f16m2[_nt]
 *   DIRECT-W (ZERO W in LDS!), 119v / 26s / 16,384 B XOR-LDS / w=12 (3 WGs/CU!).
 *   2x fewer W reads vs 128x64, 8 WMMAs per W dequant, 2D L2 swizzle, 128B NT Y.
 * ------------------------------------------------------------------------- */
static LDS union {
  qf_h16 x[2][128u][2u]; /* 16,384 B: XOR swizzled hf ^ (pj & 1) */
  float y[32u][128u];    /* 16,384 B exact fit */
} q17f_lds __attribute__((aligned(16)));

static inline __attribute__((always_inline)) void q17_f16m2_body(
    const G u32 *qw, const G f16 *qs, const G u8 *xq, G float *y, u32 rows, u32 nb,
    const G float *bias, const G float *res, u32 T, u32 xs, u32 ys, u32 rs, const int nt_y) {
  const u32 n_tx = (T + 127u) >> 7u;
  const u32 n_ry = (rows + 127u) >> 7u;
  u32 tx = wgid(), ry = tokid();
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
  const u32 p0 = tx << 7u, rb = ry << 7u;
  if (p0 >= T || rb >= rows) return;
  const u32 npp = T - p0 < 128u ? T - p0 : 128u;
  const u32 t0 = tid(), w = t0 >> 5u, l = lane(), h = l >> 4u, c = l & 15u;
  const u32 rw = rb + w * 16u;
  const u32 r_my = rw + c, rr = r_my < rows ? r_my : rows - 1u;
  const G u8 *wrow = (const G u8 *)qw + (unsigned long)rr * nb * 32u;
  const G f16 *srow = qs + (unsigned long)rr * nb;

  const u32 pj = t0 >> 1u, hf = t0 & 1u;
  const u32 pv = p0 + (pj < npp ? pj : 0u);
  const G u8 *xp = xq + (unsigned long)pv * xs + hf * 16u;
  const G float *xd = (const G float *)(xq + (unsigned long)pv * xs + 32u * nb);

  u32x4 rq;
  float rd;
#define Q17F_FETCH(kb_) do { rq = *(const G u32x4 *)(xp + ((kb_) << 5u)); rd = xd[(kb_)]; } while (0)
#define Q17F_STORE(bf_) do { q17f_lds.x[bf_][pj][hf ^ (pj & 1u)] = qf_i8x16_to_h16(rq, qf_scale128(rd)); } while (0)

  f8 acc0 = (f8)(0.0f), acc1 = (f8)(0.0f), acc2 = (f8)(0.0f), acc3 = (f8)(0.0f);
  f8 acc4 = (f8)(0.0f), acc5 = (f8)(0.0f), acc6 = (f8)(0.0f), acc7 = (f8)(0.0f);

  Q17F_FETCH(0u);
  Q17F_STORE(0u);
  lbarrier();

  u32x4 wq0 = ((const G u32x4 *)wrow)[0], wq1 = ((const G u32x4 *)wrow)[1];
  f16 ws = srow[0];
  const u32 sw0 = c & 1u, sw1 = sw0 ^ 1u;

  u32 bf = 0u;
  for (u32 kb0 = 0u; kb0 < nb; kb0++) {
    const int more = kb0 + 1u < nb;
    const u32 w_off = more ? 32u : 0u;
    const u32 s_off = more ? 1u : 0u;
    if (more) Q17F_FETCH(kb0 + 1u);
    if (rw < rows) {
      const f16 wdk = ws * (f16)128.0f;
      ws = srow[s_off];
      const G u32x4 *pn = (const G u32x4 *)(wrow + w_off);
      p17_setprio(1);
      {
        const qf_h16 bw0 = qf_i8x16_to_h16(wq0, wdk);
        wq0 = pn[0];
        acc0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(q17f_lds.x[bf][c][sw0], bw0, acc0); __asm__ volatile("" : "+v"(acc0));
        acc1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(q17f_lds.x[bf][16u + c][sw0], bw0, acc1); __asm__ volatile("" : "+v"(acc1));
        acc2 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(q17f_lds.x[bf][32u + c][sw0], bw0, acc2); __asm__ volatile("" : "+v"(acc2));
        acc3 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(q17f_lds.x[bf][48u + c][sw0], bw0, acc3); __asm__ volatile("" : "+v"(acc3));
        acc4 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(q17f_lds.x[bf][64u + c][sw0], bw0, acc4); __asm__ volatile("" : "+v"(acc4));
        acc5 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(q17f_lds.x[bf][80u + c][sw0], bw0, acc5); __asm__ volatile("" : "+v"(acc5));
        acc6 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(q17f_lds.x[bf][96u + c][sw0], bw0, acc6); __asm__ volatile("" : "+v"(acc6));
        acc7 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(q17f_lds.x[bf][112u + c][sw0], bw0, acc7); __asm__ volatile("" : "+v"(acc7));
      }
      {
        const qf_h16 bw1 = qf_i8x16_to_h16(wq1, wdk);
        wq1 = pn[1];
        acc0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(q17f_lds.x[bf][c][sw1], bw1, acc0); __asm__ volatile("" : "+v"(acc0));
        acc1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(q17f_lds.x[bf][16u + c][sw1], bw1, acc1); __asm__ volatile("" : "+v"(acc1));
        acc2 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(q17f_lds.x[bf][32u + c][sw1], bw1, acc2); __asm__ volatile("" : "+v"(acc2));
        acc3 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(q17f_lds.x[bf][48u + c][sw1], bw1, acc3); __asm__ volatile("" : "+v"(acc3));
        acc4 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(q17f_lds.x[bf][64u + c][sw1], bw1, acc4); __asm__ volatile("" : "+v"(acc4));
        acc5 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(q17f_lds.x[bf][80u + c][sw1], bw1, acc5); __asm__ volatile("" : "+v"(acc5));
        acc6 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(q17f_lds.x[bf][96u + c][sw1], bw1, acc6); __asm__ volatile("" : "+v"(acc6));
        acc7 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(q17f_lds.x[bf][112u + c][sw1], bw1, acc7); __asm__ volatile("" : "+v"(acc7));
      }
      p17_setprio(0);
      wrow += 32u;
      srow += 1u;
    }
    if (more) Q17F_STORE(bf ^ 1u);
    lbarrier();
    bf ^= 1u;
  }
#undef Q17F_FETCH
#undef Q17F_STORE

  const float bv = (bias && r_my < rows) ? bias[r_my] : 0.0f;
  const u32 col_w = (w & 3u) * 32u + l;
  const u32 r_out = rb + col_w;
  const u32 half_w = w >> 2u;
#define Q17F_EP_PASS(HP_, A0_, A1_) do { \
    const u32 _h0 = (HP_) * 32u; \
    if (_h0 < npp) { \
      const u32 _nh = npp - _h0 < 32u ? npp - _h0 : 32u; \
      if (HP_) lbarrier(); \
      _Pragma("unroll") for (u32 _v = 0u; _v < 8u; _v++) { \
        const u32 _p0 = 2u * _v + h, _p1 = 16u + _p0; \
        if (_p0 < _nh) q17f_lds.y[_p0][16u * w + c] = (A0_)[_v] + bv; \
        if (_p1 < _nh) q17f_lds.y[_p1][16u * w + c] = (A1_)[_v] + bv; \
      } \
      lbarrier(); \
      if (r_out < rows) { \
        for (u32 _pj = half_w; _pj < _nh; _pj += 2u) { \
          const u32 _pid = p0 + _h0 + _pj; \
          float _val = q17f_lds.y[_pj][col_w]; \
          if (!nt_y && res) _val += res[(unsigned long)_pid * rs + r_out]; \
          G float *_dst = y + (unsigned long)_pid * ys + r_out; \
          if (nt_y) __builtin_nontemporal_store(_val, _dst); \
          else *_dst = _val; \
        } \
      } \
    } \
  } while (0)
  Q17F_EP_PASS(0u, acc0, acc1);
  Q17F_EP_PASS(1u, acc2, acc3);
  Q17F_EP_PASS(2u, acc4, acc5);
  Q17F_EP_PASS(3u, acc6, acc7);
#undef Q17F_EP_PASS
}

KERNEL ie_gemm_q8w_128x128_f16m2(const G u32 *qw, const G f16 *qs, const G u8 *xq, G float *y, u32 rows, u32 nb,
                                 const G float *bias, const G float *res, u32 T, u32 xs, u32 ys, u32 rs) {
  q17_f16m2_body(qw, qs, xq, y, rows, nb, bias, res, T, xs, ys, rs, 0);
}
KERNEL ie_gemm_q8w_128x128_f16m2_nt(const G u32 *qw, const G f16 *qs, const G u8 *xq, G float *y, u32 rows, u32 nb,
                                    const G float *bias, const G float *res, u32 T, u32 xs, u32 ys, u32 rs) {
  q17_f16m2_body(qw, qs, xq, y, rows, nb, bias, res, T, xs, ys, rs, 1);
}

/* -------------------------------------------------------------------------
 * 17A-2: ie_gemm_q8w_128x64_v3p[_nt]
 *   DIRECT-W iu8 (0-ULP BITWISE EXACT vs v3[_nt]!), 119v / 24s / 20,480 B / w=12.
 *   Adds per-k-block s_setprio(1) (prio=8, vopd=140 vs v3's 127) with ZERO extra VGPRs!
 * ------------------------------------------------------------------------- */
static inline __attribute__((always_inline)) void q17_128x64_v3p_body(
    const G u32 *qw, const G f16 *qs, const G u8 *xq, G float *y, u32 rows, u32 nb,
    const G float *bias, const G float *res, u32 T, u32 xs, u32 ys, u32 rs, const int nt_y) {
  const u32 n_tx = (T + Q6_TP - 1u) / Q6_TP;
  const u32 n_ry = (rows + 127u) / 128u;
  u32 tx = wgid(), ry = tokid();
  if (n_ry > 1u && n_tx >= 4u) {
    const u32 lin = ry * n_tx + tx;
    const u32 g_band = (nb <= 64u) ? 8u : 4u;
    const u32 blk = g_band * n_tx, b_id = lin / blk, rem = lin - b_id * blk;
    const u32 ry0 = b_id * g_band, g_sz = n_ry - ry0 < g_band ? n_ry - ry0 : g_band;
    ry = ry0 + (rem % g_sz); tx = rem / g_sz;
  }
  const u32 p0 = tx * Q6_TP, rb = ry * 128u;
  if (p0 >= T || rb >= rows) return;
  const u32 npp = T - p0 < Q6_TP ? T - p0 : Q6_TP;
  const u32 t0 = tid(), w = t0 >> 5u, l = lane(), h = l >> 4u, c = l & 15u;
  const u32 rw = rb + w * 16u, r_my = rw + c, rr = r_my < rows ? r_my : rows - 1u;
  const G u8 *wrow = (const G u8 *)qw + (unsigned long)rr * nb * 32u;
  const G f16 *srow = qs + (unsigned long)rr * nb;
  const G u8 *xp[Q6_NQ];
  u32 lq[Q6_NQ];
#pragma unroll
  for (u32 s = 0u; s < Q6_NQ; s++) {
    const u32 i = t0 + NT * s, pj = i >> 3u, o = i & 7u;
    xp[s] = xq + (unsigned long)(p0 + (pj < npp ? pj : 0u)) * xs + o * 16u;
    lq[s] = pj * Q6_QS + o * 16u;
  }
  const u32 dk = t0 >> 6u, dj = t0 & 63u, dm = dj & 15u;
  const u32 ld = dk * Q6_TP + (dj & ~15u) + (dm & 1u) * 8u + (dm >> 1u);
  const G float *xd = (const G float *)(xq + (unsigned long)(p0 + (dj < npp ? dj : 0u)) * xs + 32u * nb) + dk;
  u32x4 rq[Q6_NQ];
  float rd;
  v8i x8z = (v8i)(0);
  __asm__ volatile("" : "+v"(x8z));
  float acc[Q6_TT][8];
#pragma unroll
  for (u32 j = 0u; j < Q6_TT; j++)
#pragma unroll
    for (u32 v = 0u; v < 8u; v++) acc[j][v] = 0.0f;

#pragma unroll
  for (u32 s = 0u; s < Q6_NQ; s++) rq[s] = *(const G u32x4 *)(xp[s]);
  rd = xd[0];
#pragma unroll
  for (u32 s = 0u; s < Q6_NQ; s++) *(LDSP u32x4 *)(q10_lds.s.q[0] + lq[s]) = rq[s];
  q10_lds.s.d[0][ld] = rd;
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
    const u32 s_next = more ? Q6_KB : 0u, w_next = more ? (Q6_KB << 5u) : 0u;
    if (more) {
#pragma unroll
      for (u32 s = 0u; s < Q6_NQ; s++) rq[s] = *(const G u32x4 *)(xp[s] + ((kb0 + Q6_KB) << 5u));
      rd = xd[kb0 + Q6_KB];
    }
    if (rw < rows) {
      float wd0 = (float)sh[0], wd1 = (float)sh[1], wd2 = (float)sh[2], wd3 = (float)sh[3];
      __asm__ volatile("" : "+v"(wd0), "+v"(wd1), "+v"(wd2), "+v"(wd3));
      const float wda[4] = {wd0, wd1, wd2, wd3};
      sh = *(const G q6_h4 *)(srow + s_next);
#pragma unroll
      for (u32 k = 0u; k < Q6_KB; k++) {
        const u32 sc = k & 1u, sn = sc ^ 1u, w_off = (k + 1u < Q6_KB) ? ((k + 1u) << 5u) : w_next;
        const G u32x4 *p = (const G u32x4 *)(wrow + w_off);
        w0[sn] = __builtin_bit_cast(x8_v4i, p[0]);
        w1[sn] = __builtin_bit_cast(x8_v4i, p[1]);
        const float wdk0 = wda[k];
        float wdk1 = wdk0;
        __asm__ volatile("" : "+v"(wdk1));
        p17_setprio(1);
#pragma unroll
        for (u32 j = 0u; j < Q6_TT; j++) {
          const LDSP u8 *ap = q10_lds.s.q[bf] + (16u * j + c) * Q6_QS + (k << 5u);
          const x8_v4i a0 = *(const LDSP x8_v4i *)ap, a1 = *(const LDSP x8_v4i *)(ap + 16u);
          const LDSP f32x4 *dp = (const LDSP f32x4 *)(q10_lds.s.d[bf] + k * Q6_TP + 16u * j + 8u * h);
          const f32x4 d0 = dp[0], d1 = dp[1];
          v8i cc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0, true, w0[sc], x8z, false);
          cc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1, true, w1[sc], cc, false);
          const float s0 = wdk0 * d0.x, s1 = wdk1 * d0.y, s2 = wdk0 * d0.z, s3 = wdk1 * d0.w;
          const float s4 = wdk0 * d1.x, s5 = wdk1 * d1.y, s6 = wdk0 * d1.z, s7 = wdk1 * d1.w;
          const float c0 = (float)cc[0], c1 = (float)cc[1], c2 = (float)cc[2], c3 = (float)cc[3];
          const float c4 = (float)cc[4], c5 = (float)cc[5], c6 = (float)cc[6], c7v = (float)cc[7];
          acc[j][0] += s0 * c0; acc[j][1] += s1 * c1; acc[j][2] += s2 * c2; acc[j][3] += s3 * c3;
          acc[j][4] += s4 * c4; acc[j][5] += s5 * c5; acc[j][6] += s6 * c6; acc[j][7] += s7 * c7v;
        }
        p17_setprio(0);
      }
      wrow += Q6_KB * 32u;
      srow += Q6_KB;
    }
    if (more) {
#pragma unroll
      for (u32 s = 0u; s < Q6_NQ; s++) *(LDSP u32x4 *)(q10_lds.s.q[bf ^ 1u] + lq[s]) = rq[s];
      q10_lds.s.d[bf ^ 1u][ld] = rd;
    }
    lbarrier();
    bf ^= 1u;
  }

  const float bv = (bias && r_my < rows) ? bias[r_my] : 0.0f;
  const u32 col_w = (w & 3u) * 32u + l, r_out = rb + col_w, half_w = w >> 2u;
  const u32 n0 = npp < 32u ? npp : 32u;
#pragma unroll
  for (u32 j = 0u; j < 2u; j++)
#pragma unroll
    for (u32 v = 0u; v < 8u; v++) {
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
    for (u32 j = 0u; j < 2u; j++)
#pragma unroll
      for (u32 v = 0u; v < 8u; v++) {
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

KERNEL ie_gemm_q8w_128x64_v3p(const G u32 *qw, const G f16 *qs, const G u8 *xq, G float *y, u32 rows, u32 nb,
                              const G float *bias, const G float *res, u32 T, u32 xs, u32 ys, u32 rs) {
  q17_128x64_v3p_body(qw, qs, xq, y, rows, nb, bias, res, T, xs, ys, rs, 0);
}
KERNEL ie_gemm_q8w_128x64_v3p_nt(const G u32 *qw, const G f16 *qs, const G u8 *xq, G float *y, u32 rows, u32 nb,
                                 const G float *bias, const G float *res, u32 T, u32 xs, u32 ys, u32 rs) {
  q17_128x64_v3p_body(qw, qs, xq, y, rows, nb, bias, res, T, xs, ys, rs, 1);
}

/* -------------------------------------------------------------------------
 * 17A-3: ie_gemm_q8w_256x64_v3[_nt]
 *   DIRECT-W iu8 (0-ULP BITWISE EXACT!), 188v / 26s / 20,480 B / w=8.
 *   2 rows/wave = 64 WMMAs/lbarrier, HALF X global + HALF X LDS traffic, 2D swizzle, 128B NT Y!
 * ------------------------------------------------------------------------- */
static LDS union {
  struct {
    u8 q[2][Q6_TP * Q6_QS];    /* 18,432 B */
    float d[2][Q6_KB * Q6_TP]; /*  2,048 B -> 20,480 B */
  } s;
  float y[16u][256u];          /* 16,384 B: 4 passes of 16 toks x 256 rows */
} q17_256_lds __attribute__((aligned(16)));

static inline __attribute__((always_inline)) void q17_256x64_v3_body(
    const G u32 *qw, const G f16 *qs, const G u8 *xq, G float *y, u32 rows, u32 nb,
    const G float *bias, const G float *res, u32 T, u32 xs, u32 ys, u32 rs, const int nt_y) {
  const u32 n_tx = (T + Q6_TP - 1u) / Q6_TP, n_ry = (rows + 255u) / 256u;
  u32 tx = wgid(), ry = tokid();
  if (n_ry > 1u && n_tx >= 4u) {
    const u32 lin = ry * n_tx + tx;
    const u32 g_band = (nb <= 64u) ? 4u : 2u;
    const u32 blk = g_band * n_tx, b_id = lin / blk, rem = lin - b_id * blk;
    const u32 ry0 = b_id * g_band, g_sz = n_ry - ry0 < g_band ? n_ry - ry0 : g_band;
    ry = ry0 + (rem % g_sz); tx = rem / g_sz;
  }
  const u32 p0 = tx * Q6_TP, rb = ry * 256u;
  if (p0 >= T || rb >= rows) return;
  const u32 npp = T - p0 < Q6_TP ? T - p0 : Q6_TP;
  const u32 t0 = tid(), w = t0 >> 5u, l = lane(), h = l >> 4u, c = l & 15u;
  const u32 rw = rb + w * 32u, r_a = rw + c, r_b = rw + 16u + c;
  const u32 rr_a = r_a < rows ? r_a : rows - 1u, rr_b = r_b < rows ? r_b : rows - 1u;
  const G u8 *wrow_a = (const G u8 *)qw + (unsigned long)rr_a * nb * 32u;
  const G u8 *wrow_b = (const G u8 *)qw + (unsigned long)rr_b * nb * 32u;
  const G f16 *srow_a = qs + (unsigned long)rr_a * nb, *srow_b = qs + (unsigned long)rr_b * nb;
  const G u8 *xp[Q6_NQ];
  u32 lq[Q6_NQ];
#pragma unroll
  for (u32 s = 0u; s < Q6_NQ; s++) {
    const u32 i = t0 + NT * s, pj = i >> 3u, o = i & 7u;
    xp[s] = xq + (unsigned long)(p0 + (pj < npp ? pj : 0u)) * xs + o * 16u;
    lq[s] = pj * Q6_QS + o * 16u;
  }
  const u32 dk = t0 >> 6u, dj = t0 & 63u, dm = dj & 15u;
  const u32 ld = dk * Q6_TP + (dj & ~15u) + (dm & 1u) * 8u + (dm >> 1u);
  const G float *xd = (const G float *)(xq + (unsigned long)(p0 + (dj < npp ? dj : 0u)) * xs + 32u * nb) + dk;
  u32x4 rq[Q6_NQ];
  float rd;
  v8i x8z = (v8i)(0);
  __asm__ volatile("" : "+v"(x8z));
  f8 acc_a[4], acc_b[4];
#pragma unroll
  for (u32 j = 0u; j < 4u; j++) { acc_a[j] = (f8)(0.0f); acc_b[j] = (f8)(0.0f); }

#pragma unroll
  for (u32 s = 0u; s < Q6_NQ; s++) rq[s] = *(const G u32x4 *)(xp[s]);
  rd = xd[0];
#pragma unroll
  for (u32 s = 0u; s < Q6_NQ; s++) *(LDSP u32x4 *)(q17_256_lds.s.q[0] + lq[s]) = rq[s];
  q17_256_lds.s.d[0][ld] = rd;
  lbarrier();

  x8_v4i w0[2][2], w1[2][2];
  q6_h4 sha, shb;
  {
    const G u32x4 *pa = (const G u32x4 *)wrow_a, *pb = (const G u32x4 *)wrow_b;
    w0[0][0] = __builtin_bit_cast(x8_v4i, pa[0]); w1[0][0] = __builtin_bit_cast(x8_v4i, pa[1]);
    w0[0][1] = __builtin_bit_cast(x8_v4i, pb[0]); w1[0][1] = __builtin_bit_cast(x8_v4i, pb[1]);
    sha = *(const G q6_h4 *)srow_a; shb = *(const G q6_h4 *)srow_b;
  }

  u32 bf = 0u;
  for (u32 kb0 = 0u; kb0 < nb; kb0 += Q6_KB) {
    const int more = kb0 + Q6_KB < nb;
    const u32 s_next = more ? Q6_KB : 0u, w_next = more ? (Q6_KB << 5u) : 0u;
    if (more) {
#pragma unroll
      for (u32 s = 0u; s < Q6_NQ; s++) rq[s] = *(const G u32x4 *)(xp[s] + ((kb0 + Q6_KB) << 5u));
      rd = xd[kb0 + Q6_KB];
    }
    if (rw < rows) {
      const f32x4 wda = __builtin_convertvector(sha, f32x4);
      const f32x4 wdb = __builtin_convertvector(shb, f32x4);
      sha = *(const G q6_h4 *)(srow_a + s_next); shb = *(const G q6_h4 *)(srow_b + s_next);
#pragma unroll
      for (u32 k = 0u; k < Q6_KB; k++) {
        const u32 sc = k & 1u, sn = sc ^ 1u, w_off = (k + 1u < Q6_KB) ? ((k + 1u) << 5u) : w_next;
        const G u32x4 *pa = (const G u32x4 *)(wrow_a + w_off), *pb = (const G u32x4 *)(wrow_b + w_off);
        w0[sn][0] = __builtin_bit_cast(x8_v4i, pa[0]); w1[sn][0] = __builtin_bit_cast(x8_v4i, pa[1]);
        w0[sn][1] = __builtin_bit_cast(x8_v4i, pb[0]); w1[sn][1] = __builtin_bit_cast(x8_v4i, pb[1]);
        const float wka = wda[k], wkb = wdb[k];
#pragma unroll
        for (u32 j = 0u; j < Q6_TT; j++) {
          const LDSP u8 *ap = q17_256_lds.s.q[bf] + (16u * j + c) * Q6_QS + (k << 5u);
          const x8_v4i a0 = *(const LDSP x8_v4i *)ap, a1 = *(const LDSP x8_v4i *)(ap + 16u);
          const LDSP f32x4 *dp = (const LDSP f32x4 *)(q17_256_lds.s.d[bf] + k * Q6_TP + 16u * j + 8u * h);
          const f32x4 d0 = dp[0], d1 = dp[1];
          const float dx[8] = {d0.x, d0.y, d0.z, d0.w, d1.x, d1.y, d1.z, d1.w};
          v8i cca = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0, true, w0[sc][0], x8z, false);
          cca = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1, true, w1[sc][0], cca, false);
#pragma unroll
          for (u32 v = 0u; v < 8u; v++) acc_a[j][v] += (wka * dx[v]) * (float)cca[v];
          __asm__ volatile("" : "+v"(acc_a[j]));
          v8i ccb = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0, true, w0[sc][1], x8z, false);
          ccb = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1, true, w1[sc][1], ccb, false);
#pragma unroll
          for (u32 v = 0u; v < 8u; v++) acc_b[j][v] += (wkb * dx[v]) * (float)ccb[v];
          __asm__ volatile("" : "+v"(acc_b[j]));
        }
      }
      wrow_a += Q6_KB * 32u; wrow_b += Q6_KB * 32u;
      srow_a += Q6_KB; srow_b += Q6_KB;
    }
    if (more) {
#pragma unroll
      for (u32 s = 0u; s < Q6_NQ; s++) *(LDSP u32x4 *)(q17_256_lds.s.q[bf ^ 1u] + lq[s]) = rq[s];
      q17_256_lds.s.d[bf ^ 1u][ld] = rd;
    }
    lbarrier();
    bf ^= 1u;
  }

  const float bva = (bias && r_a < rows) ? bias[r_a] : 0.0f;
  const float bvb = (bias && r_b < rows) ? bias[r_b] : 0.0f;
  const u32 r_out = rb + t0;
#define Q256_EP(J_) do { \
    const u32 _h0 = (J_) * 16u; \
    if (_h0 < npp) { \
      const u32 _nh = npp - _h0 < 16u ? npp - _h0 : 16u; \
      if (J_) lbarrier(); \
      _Pragma("unroll") for (u32 _v = 0u; _v < 8u; _v++) { \
        const u32 _pj = 2u * _v + h; \
        if (_pj < _nh) { \
          q17_256_lds.y[_pj][32u * w + c] = acc_a[J_][_v] + bva; \
          q17_256_lds.y[_pj][32u * w + 16u + c] = acc_b[J_][_v] + bvb; \
        } \
      } \
      lbarrier(); \
      if (r_out < rows) { \
        for (u32 _pj = 0u; _pj < _nh; _pj++) { \
          const u32 _pid = p0 + _h0 + _pj; \
          float _val = q17_256_lds.y[_pj][t0]; \
          if (!nt_y && res) _val += res[(unsigned long)_pid * rs + r_out]; \
          G float *_dst = y + (unsigned long)_pid * ys + r_out; \
          if (nt_y) __builtin_nontemporal_store(_val, _dst); \
          else *_dst = _val; \
        } \
      } \
    } \
  } while (0)
  Q256_EP(0u); Q256_EP(1u); Q256_EP(2u); Q256_EP(3u);
#undef Q256_EP
}

KERNEL ie_gemm_q8w_256x64_v3(const G u32 *qw, const G f16 *qs, const G u8 *xq, G float *y, u32 rows, u32 nb,
                             const G float *bias, const G float *res, u32 T, u32 xs, u32 ys, u32 rs) {
  q17_256x64_v3_body(qw, qs, xq, y, rows, nb, bias, res, T, xs, ys, rs, 0);
}
KERNEL ie_gemm_q8w_256x64_v3_nt(const G u32 *qw, const G f16 *qs, const G u8 *xq, G float *y, u32 rows, u32 nb,
                                const G float *bias, const G float *res, u32 T, u32 xs, u32 ys, u32 rs) {
  q17_256x64_v3_body(qw, qs, xq, y, rows, nb, bias, res, T, xs, ys, rs, 1);
}

/* -------------------------------------------------------------------------
 * 17B-1: ie_gemm_x8_f16w_wl64_f16m[_nt]
 *   LPT worklist MoE down-proj (ZERO atomics!), 100v / 34s / 18,432 B / w=12 (3 WGs/CU!).
 *   Uses K_MOE_TILE_PACK (tsz=64), WG-uniform npp<=32 skip, ax0/ax1 ping-pong, s_setprio(1),
 *   and 256B/tok coalesced f16x4 LDS epilogue (_nt eliminates 5.37 GB write-allocate RFOs!).
 * ------------------------------------------------------------------------- */
typedef f16 dwf17_h4 __attribute__((ext_vector_type(4)));
static LDS union {
  f16 x[2][QF_TP][QF_STR]; /* 18,432 B */
  f16 y[32u][128u];        /*  8,192 B */
} dwf17_lds __attribute__((aligned(16)));

static inline __attribute__((always_inline)) void x8_f16w_wl64_body(
    const G u32 *qw0, const G u16 *qs0, const G u8 *X, G u8 *Y, u32 rows, u32 nb,
    const G u32 *list, const G u32 *offs, const G u32 *tiles, const G u32 *ntiles,
    u32 qwn, u32 qsn, u32 xs, u32 ys, u32 xdiv, u32 kind, const int nt_y) {
  const u32 tid_wl = tokid();
  if (tid_wl >= ntiles[0]) return;
  const u32 rb = wgid() * 128u;
  if (rb >= rows) return;
  const u32 e = tiles[2u * tid_wl] & 0x7FFFFFFFu;
  const u32 pb = tiles[2u * tid_wl + 1u];
  const u32 p1 = offs[e + 1u];
  const u32 npp = p1 - pb < QF_TP ? p1 - pb : QF_TP;

  const u32 t0 = tid(), w = t0 >> 5u, l = lane(), h = l >> 4u, c = l & 15u;
  const u32 rw = rb + w * 16u;
  const u32 tiled = kind == IE_KIND_Q8T;
  const u32 wst = tiled ? 512u : 32u, sst = tiled ? 16u : 1u;
  const G u8 *qw = (const G u8 *)(qw0 + (unsigned long)e * qwn);
  const G f16 *qs = (const G f16 *)(qs0 + (unsigned long)e * qsn);
  const u32 rr = rw + c < rows ? rw + c : rows - 1u;
  const unsigned long bi = tiled ? (unsigned long)(rr >> 4u) * nb * 16u + (rr & 15u) : (unsigned long)rr * nb;
  const G u8 *wrow = qw + bi * 32u;
  const G f16 *srow = qs + bi;

  const u32 pj = t0 >> 2u, bk = (t0 >> 1u) & 1u, hf = t0 & 1u;
  const u32 pid_x = list[pb + (pj < npp ? pj : 0u)];
  const G u8 *xp = X + (unsigned long)(pid_x / xdiv) * xs + bk * 32u + hf * 16u;
  const G float *xd = (const G float *)(X + (unsigned long)(pid_x / xdiv) * xs + 32u * nb) + bk;

  u32x4 rq;
  float rd;
#define DWF17_FETCH(kb0_) do { rq = *(const G u32x4 *)(xp + ((kb0_) << 5u)); rd = xd[(kb0_)]; } while (0)
#define DWF17_STORE(bf_) do { *(LDSP qf_h16 *)&dwf17_lds.x[bf_][pj][bk * 32u + hf * 16u] = qf_i8x16_to_h16(rq, qf_scale128(rd)); } while (0)

  f8 acc0 = (f8)(0.0f), acc1 = (f8)(0.0f), acc2 = (f8)(0.0f), acc3 = (f8)(0.0f);
  DWF17_FETCH(0u);
  DWF17_STORE(0u);
  lbarrier();

  u32x4 w0[2], w1[2];
  f16 wd[2];
  { const G u32x4 *p = (const G u32x4 *)wrow; w0[0] = p[0]; w1[0] = p[1]; wd[0] = srow[0]; }

  const int do_hi = (npp > 32u);
  u32 bf = 0u;
  for (u32 kb0 = 0u; kb0 < nb; kb0 += QF_KB) {
    const int more = kb0 + QF_KB < nb;
    const u32 kb_next = more ? (kb0 + QF_KB) : kb0;
    const u32 w_next = more ? (QF_KB * wst) : 0u;
    const u32 s_next = more ? (QF_KB * sst) : 0u;
    if (more) DWF17_FETCH(kb_next);
    if (rw < rows) {
      p17_setprio(1);
#pragma unroll
      for (u32 k = 0u; k < QF_KB; k++) {
        const u32 sc = k & 1u, sn = sc ^ 1u;
        const u32 w_off = (k + 1u < QF_KB) ? ((k + 1u) * wst) : w_next;
        const u32 s_off = (k + 1u < QF_KB) ? ((k + 1u) * sst) : s_next;
        const G u32x4 *p = (const G u32x4 *)(wrow + w_off);
        w0[sn] = p[0]; w1[sn] = p[1]; wd[sn] = srow[s_off];
        const f16 wdk = wd[sc] * (f16)128.0f;
        {
          const qf_h16 bw0 = qf_i8x16_to_h16(w0[sc], wdk);
          qf_h16 ax0 = *(const LDSP qf_h16 *)&dwf17_lds.x[bf][c][k * 32u];
          qf_h16 ax1 = *(const LDSP qf_h16 *)&dwf17_lds.x[bf][16u + c][k * 32u];
          __asm__ volatile("" : "+v"(ax0), "+v"(ax1));
          acc0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ax0, bw0, acc0); __asm__ volatile("" : "+v"(acc0));
          if (do_hi) { ax0 = *(const LDSP qf_h16 *)&dwf17_lds.x[bf][32u + c][k * 32u]; __asm__ volatile("" : "+v"(ax0)); }
          acc1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ax1, bw0, acc1); __asm__ volatile("" : "+v"(acc1));
          if (do_hi) {
            ax1 = *(const LDSP qf_h16 *)&dwf17_lds.x[bf][48u + c][k * 32u]; __asm__ volatile("" : "+v"(ax1));
            acc2 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ax0, bw0, acc2); __asm__ volatile("" : "+v"(acc2));
            acc3 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ax1, bw0, acc3); __asm__ volatile("" : "+v"(acc3));
          }
        }
        {
          const qf_h16 bw1 = qf_i8x16_to_h16(w1[sc], wdk);
          qf_h16 ax0 = *(const LDSP qf_h16 *)&dwf17_lds.x[bf][c][k * 32u + 16u];
          qf_h16 ax1 = *(const LDSP qf_h16 *)&dwf17_lds.x[bf][16u + c][k * 32u + 16u];
          __asm__ volatile("" : "+v"(ax0), "+v"(ax1));
          acc0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ax0, bw1, acc0); __asm__ volatile("" : "+v"(acc0));
          if (do_hi) { ax0 = *(const LDSP qf_h16 *)&dwf17_lds.x[bf][32u + c][k * 32u + 16u]; __asm__ volatile("" : "+v"(ax0)); }
          acc1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ax1, bw1, acc1); __asm__ volatile("" : "+v"(acc1));
          if (do_hi) {
            ax1 = *(const LDSP qf_h16 *)&dwf17_lds.x[bf][48u + c][k * 32u + 16u]; __asm__ volatile("" : "+v"(ax1));
            acc2 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ax0, bw1, acc2); __asm__ volatile("" : "+v"(acc2));
            acc3 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ax1, bw1, acc3); __asm__ volatile("" : "+v"(acc3));
          }
        }
      }
      p17_setprio(0);
      wrow += QF_KB * wst;
      srow += QF_KB * sst;
    }
    if (more) DWF17_STORE(bf ^ 1u);
    lbarrier();
    bf ^= 1u;
  }
#undef DWF17_FETCH
#undef DWF17_STORE

  const u32 c4 = l * 4u, r_out4 = rb + c4;
  const u32 n0 = npp < 32u ? npp : 32u;
#pragma unroll
  for (u32 v = 0u; v < 8u; v++) {
    const u32 p0_o = 2u * v + h, p1_o = 16u + p0_o;
    if (p0_o < n0) dwf17_lds.y[p0_o][16u * w + c] = (f16)__builtin_fminf(__builtin_fmaxf(acc0[v], -65504.0f), 65504.0f);
    if (p1_o < n0) dwf17_lds.y[p1_o][16u * w + c] = (f16)__builtin_fminf(__builtin_fmaxf(acc1[v], -65504.0f), 65504.0f);
  }
  lbarrier();
  if (r_out4 < rows) {
    for (u32 pj_o = w; pj_o < n0; pj_o += 8u) {
      const u32 pid = list[pb + pj_o];
      G dwf17_h4 *dst = (G dwf17_h4 *)((G f16 *)(Y + (unsigned long)pid * ys) + r_out4);
      const dwf17_h4 v4 = *(const LDSP dwf17_h4 *)&dwf17_lds.y[pj_o][c4];
      if (nt_y) __builtin_nontemporal_store(v4, dst);
      else *dst = v4;
    }
  }
  if (do_hi) {
    const u32 n1 = npp - 32u;
    lbarrier();
#pragma unroll
    for (u32 v = 0u; v < 8u; v++) {
      const u32 p0_o = 2u * v + h, p1_o = 16u + p0_o;
      if (p0_o < n1) dwf17_lds.y[p0_o][16u * w + c] = (f16)__builtin_fminf(__builtin_fmaxf(acc2[v], -65504.0f), 65504.0f);
      if (p1_o < n1) dwf17_lds.y[p1_o][16u * w + c] = (f16)__builtin_fminf(__builtin_fmaxf(acc3[v], -65504.0f), 65504.0f);
    }
    lbarrier();
    if (r_out4 < rows) {
      for (u32 pj_o = w; pj_o < n1; pj_o += 8u) {
        const u32 pid = list[pb + 32u + pj_o];
        G dwf17_h4 *dst = (G dwf17_h4 *)((G f16 *)(Y + (unsigned long)pid * ys) + r_out4);
        const dwf17_h4 v4 = *(const LDSP dwf17_h4 *)&dwf17_lds.y[pj_o][c4];
        if (nt_y) __builtin_nontemporal_store(v4, dst);
        else *dst = v4;
      }
    }
  }
}

KERNEL ie_gemm_x8_f16w_wl64_f16m(const G u32 *qw0, const G u16 *qs0, const G u8 *X, G u8 *Y, u32 rows, u32 nb,
                                 const G u32 *list, const G u32 *offs, const G u32 *tiles, const G u32 *ntiles,
                                 u32 qwn, u32 qsn, u32 xs, u32 ys, u32 xdiv, u32 kind) {
  x8_f16w_wl64_body(qw0, qs0, X, Y, rows, nb, list, offs, tiles, ntiles, qwn, qsn, xs, ys, xdiv, kind, 0);
}
KERNEL ie_gemm_x8_f16w_wl64_f16m_nt(const G u32 *qw0, const G u16 *qs0, const G u8 *X, G u8 *Y, u32 rows, u32 nb,
                                    const G u32 *list, const G u32 *offs, const G u32 *tiles, const G u32 *ntiles,
                                    u32 qwn, u32 qsn, u32 xs, u32 ys, u32 xdiv, u32 kind) {
  x8_f16w_wl64_body(qw0, qs0, X, Y, rows, nb, list, offs, tiles, ntiles, qwn, qsn, xs, ys, xdiv, kind, 1);
}

/* -------------------------------------------------------------------------
 * 17B-2: ie_gemm_x8_gul_wl64_v2
 *   Upgrades proven -8.8 ms 14B gul_wl64_f16m: ax0/ax1 ping-pong + s_setprio(1) + fast exp2 SiLU.
 *   96v / 34s / 18,432 B / w=16 (3 WGs/CU!).
 * ------------------------------------------------------------------------- */
KERNEL ie_gemm_x8_gul_wl64_v2(const G u32 *qw0, const G u16 *qs0, const G u8 *X, G u8 *MQ, u32 eff, u32 nb,
                              const G u32 *list, const G u32 *offs, const G u32 *tiles, const G u32 *ntiles,
                              u32 qwn, u32 qsn, u32 xs, u32 qstr, u32 xdiv, u32 kind) {
  const u32 tid_wl = tokid();
  if (tid_wl >= ntiles[0]) return;
  const u32 rb = wgid() * 64u;
  if (rb >= eff) return;
  const u32 e = tiles[2u * tid_wl] & 0x7FFFFFFFu;
  const u32 pb = tiles[2u * tid_wl + 1u];
  const u32 p1 = offs[e + 1u];
  const u32 npp = p1 - pb < QF_TP ? p1 - pb : QF_TP;

  const u32 t0 = tid(), w = t0 >> 5u, l = lane(), h = l >> 4u, c = l & 15u;
  const u32 rw = (w >= 4u ? eff : 0u) + rb + (w & 3u) * 16u;
  const u32 tiled = kind == IE_KIND_Q8T;
  const u32 wst = tiled ? 512u : 32u, sst = tiled ? 16u : 1u;
  const G u8 *qw = (const G u8 *)(qw0 + (unsigned long)e * qwn);
  const G f16 *qs = (const G f16 *)(qs0 + (unsigned long)e * qsn);
  const u32 rr = rw + c;
  const unsigned long bi = tiled ? (unsigned long)(rr >> 4u) * nb * 16u + (rr & 15u) : (unsigned long)rr * nb;
  const G u8 *wrow = qw + bi * 32u;
  const G f16 *srow = qs + bi;

  const u32 pj = t0 >> 2u, bk = (t0 >> 1u) & 1u, hf = t0 & 1u;
  const u32 pid_x = list[pb + (pj < npp ? pj : 0u)];
  const G u8 *xp = X + (unsigned long)(pid_x / xdiv) * xs + bk * 32u + hf * 16u;
  const G float *xd = (const G float *)(X + (unsigned long)(pid_x / xdiv) * xs + 32u * nb) + bk;

  u32x4 rq;
  float rd;
#define G17_FETCH(kb0_) do { rq = *(const G u32x4 *)(xp + ((kb0_) << 5u)); rd = xd[(kb0_)]; } while (0)
#define G17_STORE(bf_) do { *(LDSP qf_h16 *)&gwf64_lds.x[bf_][pj][bk * 32u + hf * 16u] = qf_i8x16_to_h16(rq, qf_scale128(rd)); } while (0)

  f8 acc0 = (f8)(0.0f), acc1 = (f8)(0.0f), acc2 = (f8)(0.0f), acc3 = (f8)(0.0f);
  G17_FETCH(0u);
  G17_STORE(0u);
  lbarrier();

  u32x4 w0[2], w1[2];
  f16 wd[2];
  { const G u32x4 *p = (const G u32x4 *)wrow; w0[0] = p[0]; w1[0] = p[1]; wd[0] = srow[0]; }

  const int do_hi = (npp > 32u);
  u32 bf = 0u;
  for (u32 kb0 = 0u; kb0 < nb; kb0 += QF_KB) {
    const int more = kb0 + QF_KB < nb;
    const u32 kb_next = more ? (kb0 + QF_KB) : kb0;
    const u32 w_next = more ? (QF_KB * wst) : 0u;
    const u32 s_next = more ? (QF_KB * sst) : 0u;
    if (more) G17_FETCH(kb_next);
    p17_setprio(1);
#pragma unroll
    for (u32 k = 0u; k < QF_KB; k++) {
      const u32 sc = k & 1u, sn = sc ^ 1u;
      const u32 w_off = (k + 1u < QF_KB) ? ((k + 1u) * wst) : w_next;
      const u32 s_off = (k + 1u < QF_KB) ? ((k + 1u) * sst) : s_next;
      const G u32x4 *p = (const G u32x4 *)(wrow + w_off);
      w0[sn] = p[0]; w1[sn] = p[1]; wd[sn] = srow[s_off];
      const f16 wdk = wd[sc] * (f16)128.0f;
      {
        const qf_h16 bw0 = qf_i8x16_to_h16(w0[sc], wdk);
        qf_h16 ax0 = *(const LDSP qf_h16 *)&gwf64_lds.x[bf][c][k * 32u];
        qf_h16 ax1 = *(const LDSP qf_h16 *)&gwf64_lds.x[bf][16u + c][k * 32u];
        __asm__ volatile("" : "+v"(ax0), "+v"(ax1));
        acc0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ax0, bw0, acc0); __asm__ volatile("" : "+v"(acc0));
        if (do_hi) { ax0 = *(const LDSP qf_h16 *)&gwf64_lds.x[bf][32u + c][k * 32u]; __asm__ volatile("" : "+v"(ax0)); }
        acc1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ax1, bw0, acc1); __asm__ volatile("" : "+v"(acc1));
        if (do_hi) {
          ax1 = *(const LDSP qf_h16 *)&gwf64_lds.x[bf][48u + c][k * 32u]; __asm__ volatile("" : "+v"(ax1));
          acc2 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ax0, bw0, acc2); __asm__ volatile("" : "+v"(acc2));
          acc3 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ax1, bw0, acc3); __asm__ volatile("" : "+v"(acc3));
        }
      }
      {
        const qf_h16 bw1 = qf_i8x16_to_h16(w1[sc], wdk);
        qf_h16 ax0 = *(const LDSP qf_h16 *)&gwf64_lds.x[bf][c][k * 32u + 16u];
        qf_h16 ax1 = *(const LDSP qf_h16 *)&gwf64_lds.x[bf][16u + c][k * 32u + 16u];
        __asm__ volatile("" : "+v"(ax0), "+v"(ax1));
        acc0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ax0, bw1, acc0); __asm__ volatile("" : "+v"(acc0));
        if (do_hi) { ax0 = *(const LDSP qf_h16 *)&gwf64_lds.x[bf][32u + c][k * 32u + 16u]; __asm__ volatile("" : "+v"(ax0)); }
        acc1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ax1, bw1, acc1); __asm__ volatile("" : "+v"(acc1));
        if (do_hi) {
          ax1 = *(const LDSP qf_h16 *)&gwf64_lds.x[bf][48u + c][k * 32u + 16u]; __asm__ volatile("" : "+v"(ax1));
          acc2 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ax0, bw1, acc2); __asm__ volatile("" : "+v"(acc2));
          acc3 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ax1, bw1, acc3); __asm__ volatile("" : "+v"(acc3));
        }
      }
    }
    p17_setprio(0);
    wrow += QF_KB * wst;
    srow += QF_KB * sst;
    if (more) G17_STORE(bf ^ 1u);
    lbarrier();
    bf ^= 1u;
  }
#undef G17_FETCH
#undef G17_STORE

  const u32 blk = w & 1u, wtok = w >> 1u, b_idx = (rb >> 5u) + blk, nb_eff = eff >> 5u;
  const u32 n0 = npp < 32u ? npp : 32u;
#pragma unroll
  for (u32 v = 0u; v < 8u; v++) {
    const u32 p0_o = 2u * v + h, p1_o = 16u + p0_o;
    if (p0_o < n0) gwf64_lds.y[p0_o][16u * w + c] = acc0[v];
    if (p1_o < n0) gwf64_lds.y[p1_o][16u * w + c] = acc1[v];
  }
  lbarrier();
  for (u32 pj_o = wtok; pj_o < n0; pj_o += 4u) {
    const u32 pid = list[pb + pj_o];
    const float g = gwf64_lds.y[pj_o][32u * blk + l];
    const float u = gwf64_lds.y[pj_o][64u + 32u * blk + l];
    quant_wave(p17_fast_silu(g) * u, b_idx, MQ + (unsigned long)pid * qstr, nb_eff);
  }
  if (do_hi) {
    const u32 n1 = npp - 32u;
    lbarrier();
#pragma unroll
    for (u32 v = 0u; v < 8u; v++) {
      const u32 p0_o = 2u * v + h, p1_o = 16u + p0_o;
      if (p0_o < n1) gwf64_lds.y[p0_o][16u * w + c] = acc2[v];
      if (p1_o < n1) gwf64_lds.y[p1_o][16u * w + c] = acc3[v];
    }
    lbarrier();
    for (u32 pj_o = wtok; pj_o < n1; pj_o += 4u) {
      const u32 pid = list[pb + 32u + pj_o];
      const float g = gwf64_lds.y[pj_o][32u * blk + l];
      const float u = gwf64_lds.y[pj_o][64u + 32u * blk + l];
      quant_wave(p17_fast_silu(g) * u, b_idx, MQ + (unsigned long)pid * qstr, nb_eff);
    }
  }
}
#endif
#if defined(__GFX11__) && !defined(X8_SFX)
/* === Patch 18B: DIRECT-W FP16 WMMA rows=260 GEMMs (260x64_f16m & 260x32_f16m) === */
static inline __attribute__((always_inline)) void p18_setprio(int p) {
#if !defined(IE_CPU_SIM)
  if (p) __builtin_amdgcn_s_setprio(1);
  else   __builtin_amdgcn_s_setprio(0);
#else
  (void)p;
#endif
}

static LDS union {
  qf_h16 x64[2u][64u][4u];  /* 16,384 B: [buf][pj][2*k + (hf ^ (pj & 1))] */
  qf_h16 x32[2u][32u][8u];  /* 16,384 B: [buf][pj][2*k + (hf ^ (pj & 1))] */
  float y[16u][264u];       /* 16,896 B (<= 20KB = 3 WGs/CU LDS cap!) */
} q18_260_lds __attribute__((aligned(16)));

static inline __attribute__((always_inline)) void q18_260_store_ep(
    G float *y, const G float *res, u32 p0, u32 j0, u32 nj, u32 ys, u32 rs, u32 w, u32 l) {
  for (u32 pj_o = w; pj_o < nj; pj_o += 8u) {
    const u32 pid = p0 + j0 + pj_o;
    G float *dst = y + (unsigned long)pid * ys;
    const G float *rp = res ? (res + (unsigned long)pid * rs) : 0;
#pragma clang loop unroll(disable)
    for (u32 ci = 0u; ci < 8u; ci++) {
      const u32 col = ci * 32u + l;
      float val = q18_260_lds.y[pj_o][col];
      if (rp) val += rp[col];
      dst[col] = val;
    }
    if (l < 4u) {
      const u32 col = 256u + l;
      float val = q18_260_lds.y[pj_o][col];
      if (rp) val += rp[col];
      dst[col] = val;
    }
  }
}

KERNEL ie_gemm_q8w_260x64_f16m(const G u32 *qw, const G f16 *qs, const G u8 *xq, G float *y, u32 rows, u32 nb,
                               const G float *bias, const G float *res, u32 T, u32 xs, u32 ys, u32 rs) {
  (void)rows;
  const u32 p0 = wgid() << 6u;
  if (p0 >= T) return;
  const u32 npp = (T - p0 < 64u) ? (T - p0) : 64u;
  const u32 t0 = tid(), l = lane(), h = l >> 4u, c = l & 15u;
  const u32 w = (u32)__builtin_amdgcn_readfirstlane((int)(t0 >> 5u));
  const u32 r0 = 16u * w + c, r1 = 128u + r0;
  const unsigned long w128_b = 128ul * (unsigned long)nb * 32ul;
  const unsigned long s128_n = 128ul * (unsigned long)nb;
  const G u8 *wrow0 = (const G u8 *)qw + (unsigned long)r0 * nb * 32u;
  const G f16 *srow0 = qs + (unsigned long)r0 * nb;
  const u32 re = 256u + (c & 3u);
  const G u8 *wrowe = (const G u8 *)qw + (unsigned long)re * nb * 32u;
  const G f16 *srowe = qs + (unsigned long)re * nb;

  const u32 pj = t0 >> 2u, bk = (t0 >> 1u) & 1u, hf = t0 & 1u;
  const u32 pv = p0 + (pj < npp ? pj : 0u);
  const G u8 *xp = xq + (unsigned long)pv * xs + bk * 32u + hf * 16u;
  const G float *xd = (const G float *)(xq + (unsigned long)pv * xs + 32u * nb) + bk;

  u32x4 rq;
  float rd;
#define Q260F_FETCH(kb_) do { rq = *(const G u32x4 *)(xp + ((kb_) << 5u)); rd = xd[(kb_)]; } while (0)
#define Q260F_STORE(bf_) do { \
    q18_260_lds.x64[bf_][pj][bk * 2u + (hf ^ (pj & 1u))] = qf_i8x16_to_h16(rq, qf_scale128(rd)); \
  } while (0)

  f8 a0_0 = (f8)(0.0f), a0_1 = (f8)(0.0f), a0_2 = (f8)(0.0f), a0_3 = (f8)(0.0f);
  f8 a1_0 = (f8)(0.0f), a1_1 = (f8)(0.0f), a1_2 = (f8)(0.0f), a1_3 = (f8)(0.0f);
  f8 ae   = (f8)(0.0f);

  Q260F_FETCH(0u);
  Q260F_STORE(0u);
  lbarrier();

  u32x4 wq0 = ((const G u32x4 *)wrow0)[0], wq1 = ((const G u32x4 *)wrow0)[1];
  f16 ws = srow0[0];
  const u32 sw0 = c & 1u, sw1 = sw0 ^ 1u;

#define Q260F_4WMMA(BW_, SW_, A0_, A1_, A2_, A3_) do { \
    qf_h16 _ax0 = q18_260_lds.x64[bf][c][(SW_)]; \
    qf_h16 _ax1 = q18_260_lds.x64[bf][16u + c][(SW_)]; \
    __asm__ volatile("" : "+v"(_ax0), "+v"(_ax1)); \
    (A0_) = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(_ax0, (BW_), (A0_)); __asm__ volatile("" : "+v"(A0_)); \
    _ax0 = q18_260_lds.x64[bf][32u + c][(SW_)]; __asm__ volatile("" : "+v"(_ax0)); \
    (A1_) = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(_ax1, (BW_), (A1_)); __asm__ volatile("" : "+v"(A1_)); \
    _ax1 = q18_260_lds.x64[bf][48u + c][(SW_)]; __asm__ volatile("" : "+v"(_ax1)); \
    (A2_) = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(_ax0, (BW_), (A2_)); __asm__ volatile("" : "+v"(A2_)); \
    (A3_) = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(_ax1, (BW_), (A3_)); __asm__ volatile("" : "+v"(A3_)); \
  } while (0)

  u32 bf = 0u;
  for (u32 kb0 = 0u; kb0 < nb; kb0 += 2u) {
    const int more = (kb0 + 2u < nb);
    if (more) Q260F_FETCH(kb0 + 2u);

#pragma unroll
    for (u32 k = 0u; k < 2u; k++) {
      const u32 k_off = k << 5u;
      const u32 sw_k0 = 2u * k + sw0, sw_k1 = 2u * k + sw1;
      {
        const f16 wdk = ws * (f16)128.0f;
        const G u32x4 *p1 = (const G u32x4 *)(wrow0 + w128_b + k_off);
        ws = srow0[s128_n + k];
        p18_setprio(1);
        { const qf_h16 bw0 = qf_i8x16_to_h16(wq0, wdk); wq0 = p1[0]; Q260F_4WMMA(bw0, sw_k0, a0_0, a0_1, a0_2, a0_3); }
        { const qf_h16 bw1 = qf_i8x16_to_h16(wq1, wdk); wq1 = p1[1]; Q260F_4WMMA(bw1, sw_k1, a0_0, a0_1, a0_2, a0_3); }
        p18_setprio(0);
      }
      {
        const f16 wdk = ws * (f16)128.0f;
        const u32 wn_off = (k == 0u) ? 32u : (more ? 64u : 0u);
        const u32 sn_off = (k == 0u) ? 1u  : (more ? 2u  : 0u);
        const G u32x4 *p0n = (const G u32x4 *)(wrow0 + wn_off);
        ws = srow0[sn_off];
        p18_setprio(1);
        { const qf_h16 bw0 = qf_i8x16_to_h16(wq0, wdk); wq0 = p0n[0]; Q260F_4WMMA(bw0, sw_k0, a1_0, a1_1, a1_2, a1_3); }
        { const qf_h16 bw1 = qf_i8x16_to_h16(wq1, wdk); wq1 = p0n[1]; Q260F_4WMMA(bw1, sw_k1, a1_0, a1_1, a1_2, a1_3); }
        p18_setprio(0);
      }
      if (w < 4u) {
        const G u32x4 *pe = (const G u32x4 *)(wrowe + k_off);
        const f16 wdke = srowe[k] * (f16)128.0f;
        const qf_h16 bwe0 = qf_i8x16_to_h16(pe[0], wdke);
        const qf_h16 bwe1 = qf_i8x16_to_h16(pe[1], wdke);
        ae = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(q18_260_lds.x64[bf][16u * w + c][sw_k0], bwe0, ae);
        ae = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(q18_260_lds.x64[bf][16u * w + c][sw_k1], bwe1, ae);
        __asm__ volatile("" : "+v"(ae));
      }
    }
    wrow0 += 64u; wrowe += 64u;
    srow0 += 2u;  srowe += 2u;
    if (more) Q260F_STORE(bf ^ 1u);
    lbarrier();
    bf ^= 1u;
  }
#undef Q260F_FETCH
#undef Q260F_STORE
#undef Q260F_4WMMA

  const float bv0 = bias ? bias[r0] : 0.0f;
  const float bv1 = bias ? bias[r1] : 0.0f;
  const float bve = (bias && w < 4u && c < 4u) ? bias[256u + c] : 0.0f;
#define Q260F_EP(J_, A0_, A1_) do { \
    const u32 _j0 = (J_) * 16u; \
    if (_j0 < npp) { \
      const u32 _nj = (npp - _j0 < 16u) ? (npp - _j0) : 16u; \
      if (J_) lbarrier(); \
      _Pragma("unroll") for (u32 _v = 0u; _v < 8u; _v++) { \
        const u32 _pj = 2u * _v + h; \
        if (_pj < _nj) { \
          q18_260_lds.y[_pj][r0] = (A0_)[_v] + bv0; \
          q18_260_lds.y[_pj][r1] = (A1_)[_v] + bv1; \
          if (w == (J_) && c < 4u) q18_260_lds.y[_pj][256u + c] = ae[_v] + bve; \
        } \
      } \
      lbarrier(); \
      q18_260_store_ep(y, res, p0, _j0, _nj, ys, rs, w, l); \
    } \
  } while (0)
  Q260F_EP(0u, a0_0, a1_0);
  Q260F_EP(1u, a0_1, a1_1);
  Q260F_EP(2u, a0_2, a1_2);
  Q260F_EP(3u, a0_3, a1_3);
#undef Q260F_EP
}

KERNEL ie_gemm_q8w_260x32_f16m(const G u32 *qw, const G f16 *qs, const G u8 *xq, G float *y, u32 rows, u32 nb,
                               const G float *bias, const G float *res, u32 T, u32 xs, u32 ys, u32 rs) {
  (void)rows;
  const u32 p0 = wgid() << 5u;
  if (p0 >= T) return;
  const u32 npp = (T - p0 < 32u) ? (T - p0) : 32u;
  const u32 t0 = tid(), l = lane(), h = l >> 4u, c = l & 15u;
  const u32 w = (u32)__builtin_amdgcn_readfirstlane((int)(t0 >> 5u));
  const u32 r0 = 16u * w + c, r1 = 128u + r0;
  const unsigned long w128_b = 128ul * (unsigned long)nb * 32ul;
  const unsigned long s128_n = 128ul * (unsigned long)nb;
  const G u8 *wrow0 = (const G u8 *)qw + (unsigned long)r0 * nb * 32u;
  const G f16 *srow0 = qs + (unsigned long)r0 * nb;
  const u32 re = 256u + (c & 3u);

  const u32 pj = t0 >> 3u, bk = (t0 >> 1u) & 3u, hf = t0 & 1u;
  const u32 pv = p0 + (pj < npp ? pj : 0u);
  const G u8 *xp = xq + (unsigned long)pv * xs + bk * 32u + hf * 16u;
  const G float *xd = (const G float *)(xq + (unsigned long)pv * xs + 32u * nb) + bk;

  u32x4 rq;
  float rd;
#define Q26032_FETCH(kb_) do { rq = *(const G u32x4 *)(xp + ((kb_) << 5u)); rd = xd[(kb_)]; } while (0)
#define Q26032_STORE(bf_) do { \
    q18_260_lds.x32[bf_][pj][bk * 2u + (hf ^ (pj & 1u))] = qf_i8x16_to_h16(rq, qf_scale128(rd)); \
  } while (0)

  f8 a0_0 = (f8)(0.0f), a0_1 = (f8)(0.0f);
  f8 a1_0 = (f8)(0.0f), a1_1 = (f8)(0.0f);
  f8 ae   = (f8)(0.0f);

  Q26032_FETCH(0u);
  Q26032_STORE(0u);
  lbarrier();

  u32x4 wq0 = ((const G u32x4 *)wrow0)[0], wq1 = ((const G u32x4 *)wrow0)[1];
  f16 ws = srow0[0];
  const u32 sw0 = c & 1u, sw1 = sw0 ^ 1u;

  u32 bf = 0u;
  for (u32 kb0 = 0u; kb0 < nb; kb0 += 4u) {
    const int more = (kb0 + 4u < nb);
    if (more) Q26032_FETCH(kb0 + 4u);

#pragma clang loop unroll(disable)
    for (u32 k = 0u; k < 4u; k++) {
      const u32 k_off = k << 5u;
      const u32 sw_k0 = 2u * k + sw0, sw_k1 = 2u * k + sw1;
      {
        const f16 wdk = ws * (f16)128.0f;
        const G u32x4 *p1 = (const G u32x4 *)(wrow0 + w128_b + k_off);
        ws = srow0[s128_n + k];
        p18_setprio(1);
        {
          const qf_h16 bw0 = qf_i8x16_to_h16(wq0, wdk);
          wq0 = p1[0];
          a0_0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(q18_260_lds.x32[bf][c][sw_k0], bw0, a0_0); __asm__ volatile("" : "+v"(a0_0));
          a0_1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(q18_260_lds.x32[bf][16u + c][sw_k0], bw0, a0_1); __asm__ volatile("" : "+v"(a0_1));
        }
        {
          const qf_h16 bw1 = qf_i8x16_to_h16(wq1, wdk);
          wq1 = p1[1];
          a0_0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(q18_260_lds.x32[bf][c][sw_k1], bw1, a0_0); __asm__ volatile("" : "+v"(a0_0));
          a0_1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(q18_260_lds.x32[bf][16u + c][sw_k1], bw1, a0_1); __asm__ volatile("" : "+v"(a0_1));
        }
        p18_setprio(0);
      }
      {
        const f16 wdk = ws * (f16)128.0f;
        const u32 wn_off = (k + 1u < 4u) ? ((k + 1u) << 5u) : (more ? 128u : 0u);
        const u32 sn_off = (k + 1u < 4u) ? (k + 1u) : (more ? 4u : 0u);
        const G u32x4 *p0n = (const G u32x4 *)(wrow0 + wn_off);
        ws = srow0[sn_off];
        p18_setprio(1);
        {
          const qf_h16 bw0 = qf_i8x16_to_h16(wq0, wdk);
          wq0 = p0n[0];
          a1_0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(q18_260_lds.x32[bf][c][sw_k0], bw0, a1_0); __asm__ volatile("" : "+v"(a1_0));
          a1_1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(q18_260_lds.x32[bf][16u + c][sw_k0], bw0, a1_1); __asm__ volatile("" : "+v"(a1_1));
        }
        {
          const qf_h16 bw1 = qf_i8x16_to_h16(wq1, wdk);
          wq1 = p0n[1];
          a1_0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(q18_260_lds.x32[bf][c][sw_k1], bw1, a1_0); __asm__ volatile("" : "+v"(a1_0));
          a1_1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(q18_260_lds.x32[bf][16u + c][sw_k1], bw1, a1_1); __asm__ volatile("" : "+v"(a1_1));
        }
        p18_setprio(0);
      }
      if (w < 2u) {
        const unsigned long bie = (unsigned long)re * nb + (kb0 + k);
        const G u32x4 *pe = (const G u32x4 *)((const G u8 *)qw + bie * 32ul);
        const f16 wdke = qs[bie] * (f16)128.0f;
        const qf_h16 bwe0 = qf_i8x16_to_h16(pe[0], wdke);
        const qf_h16 bwe1 = qf_i8x16_to_h16(pe[1], wdke);
        ae = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(q18_260_lds.x32[bf][16u * w + c][sw_k0], bwe0, ae);
        ae = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(q18_260_lds.x32[bf][16u * w + c][sw_k1], bwe1, ae);
        __asm__ volatile("" : "+v"(ae));
      }
    }
    wrow0 += 128u;
    srow0 += 4u;
    if (more) Q26032_STORE(bf ^ 1u);
    lbarrier();
    bf ^= 1u;
  }
#undef Q26032_FETCH
#undef Q26032_STORE

  const float bv0 = bias ? bias[r0] : 0.0f;
  const float bv1 = bias ? bias[r1] : 0.0f;
  const float bve = (bias && w < 2u && c < 4u) ? bias[256u + c] : 0.0f;
#define Q26032_EP(J_, A0_, A1_) do { \
    const u32 _j0 = (J_) * 16u; \
    if (_j0 < npp) { \
      const u32 _nj = (npp - _j0 < 16u) ? (npp - _j0) : 16u; \
      if (J_) lbarrier(); \
      _Pragma("unroll") for (u32 _v = 0u; _v < 8u; _v++) { \
        const u32 _pj = 2u * _v + h; \
        if (_pj < _nj) { \
          q18_260_lds.y[_pj][r0] = (A0_)[_v] + bv0; \
          q18_260_lds.y[_pj][r1] = (A1_)[_v] + bv1; \
          if (w == (J_) && c < 4u) q18_260_lds.y[_pj][256u + c] = ae[_v] + bve; \
        } \
      } \
      lbarrier(); \
      q18_260_store_ep(y, res, p0, _j0, _nj, ys, rs, w, l); \
    } \
  } while (0)
  Q26032_EP(0u, a0_0, a1_0);
  Q26032_EP(1u, a0_1, a1_1);
#undef Q26032_EP
}


/* === PATCH 19: NATIVE INT8 WMMA (iu8) EVERYWHERE === */
#define P19_128_TP 128u
#define P19_128_KB 2u
#define P19_128_QS 80u   /* 64 B data + 16 B pad -> 0-conflict 16-lane ds_load_b128 */

typedef f16 p19_h2 __attribute__((ext_vector_type(2)));

#if defined(IE_CPU_SIM)
#define p19_rfl(x) (x)
#else
#define p19_rfl(x) __builtin_amdgcn_readfirstlane((int)(x))
#endif

/* VOPD-friendly iu8 scale-convert-fmac: 0 v_fma_mix, max v_dual_mul_f32 + v_dual_fmac_f32 */
#define P19_IU8_ACC(ACC_, CC_, WK0_, WK1_, D0_, D1_) do { \
    const float _s0 = (WK0_) * (D0_).x, _s1 = (WK1_) * (D0_).y, _s2 = (WK0_) * (D0_).z, _s3 = (WK1_) * (D0_).w; \
    const float _s4 = (WK0_) * (D1_).x, _s5 = (WK1_) * (D1_).y, _s6 = (WK0_) * (D1_).z, _s7 = (WK1_) * (D1_).w; \
    const float _c0 = (float)(CC_)[0], _c1 = (float)(CC_)[1], _c2 = (float)(CC_)[2], _c3 = (float)(CC_)[3]; \
    const float _c4 = (float)(CC_)[4], _c5 = (float)(CC_)[5], _c6 = (float)(CC_)[6], _c7 = (float)(CC_)[7]; \
    (ACC_)[0] += _s0 * _c0; (ACC_)[1] += _s1 * _c1; (ACC_)[2] += _s2 * _c2; (ACC_)[3] += _s3 * _c3; \
    (ACC_)[4] += _s4 * _c4; (ACC_)[5] += _s5 * _c5; (ACC_)[6] += _s6 * _c6; (ACC_)[7] += _s7 * _c7; \
  } while (0)

/* -------------------------------------------------------------------------
 * 19A-1: ie_gemm_q8w_256x64_v4[_nt]
 *   0-ULP exact iu8, 174v / 26s / 20,480 B / w=8 (2 WGs/CU), 0 v_fma_mix, vopd=228.
 * ------------------------------------------------------------------------- */
static LDS union {
  struct {
    u8 q[2][Q6_TP * Q6_QS];    /* 18,432 B */
    float d[2][Q6_KB * Q6_TP]; /*  2,048 B -> 20,480 B */
  } s;
  float y[16u][256u];          /* 16,384 B */
} p19_256_lds __attribute__((aligned(16)));

static inline __attribute__((always_inline)) void p19_256x64_v4_body(
    const G u32 *qw, const G f16 *qs, const G u8 *xq, G float *y, u32 rows, u32 nb,
    const G float *bias, const G float *res, u32 T, u32 xs, u32 ys, u32 rs, const int nt_y) {
  const u32 n_tx = (T + Q6_TP - 1u) / Q6_TP, n_ry = (rows + 255u) / 256u;
  u32 tx = wgid(), ry = tokid();
  if (n_ry > 1u && n_tx >= 4u) {
    const u32 lin = ry * n_tx + tx;
    const u32 g_band = (nb <= 64u) ? 4u : 2u;
    const u32 blk = g_band * n_tx, b_id = lin / blk, rem = lin - b_id * blk;
    const u32 ry0 = b_id * g_band, g_sz = n_ry - ry0 < g_band ? n_ry - ry0 : g_band;
    ry = ry0 + (rem % g_sz); tx = rem / g_sz;
  }
  const u32 p0 = tx * Q6_TP, rb = ry * 256u;
  if (p0 >= T || rb >= rows) return;
  const u32 npp = T - p0 < Q6_TP ? T - p0 : Q6_TP;
  const u32 t0 = tid(), w = (u32)p19_rfl(t0 >> 5u), l = lane(), h = l >> 4u, c = l & 15u;
  const u32 rw = rb + w * 32u, r_a = rw + c, r_b = rw + 16u + c;
  const u32 rr_a = r_a < rows ? r_a : rows - 1u, rr_b = r_b < rows ? r_b : rows - 1u;
  const G u8 *wrow_a = (const G u8 *)qw + (unsigned long)rr_a * nb * 32u;
  const G u8 *wrow_b = (const G u8 *)qw + (unsigned long)rr_b * nb * 32u;
  const G f16 *srow_a = qs + (unsigned long)rr_a * nb, *srow_b = qs + (unsigned long)rr_b * nb;

  const u32 pj0 = t0 >> 3u, o0 = t0 & 7u;
  const G u8 *xp0 = xq + (unsigned long)(p0 + (pj0 < npp ? pj0 : 0u)) * xs + o0 * 16u;
  const u32 lq0 = pj0 * Q6_QS + o0 * 16u;
  const u32 pj1 = 32u + pj0;
  const G u8 *xp1 = xq + (unsigned long)(p0 + (pj1 < npp ? pj1 : 0u)) * xs + o0 * 16u;
  const u32 lq1 = pj1 * Q6_QS + o0 * 16u;

  const u32 dk = t0 >> 6u, dj = t0 & 63u, dm = dj & 15u;
  const u32 ld = dk * Q6_TP + (dj & ~15u) + (dm & 1u) * 8u + (dm >> 1u);
  const G float *xd = (const G float *)(xq + (unsigned long)(p0 + (dj < npp ? dj : 0u)) * xs + 32u * nb) + dk;

  u32x4 rq0, rq1;
  float rd;
  v8i x8z = (v8i)(0);
  __asm__ volatile("" : "+v"(x8z));
  f8 aa0 = (f8)(0.0f), aa1 = (f8)(0.0f), aa2 = (f8)(0.0f), aa3 = (f8)(0.0f);
  f8 ab0 = (f8)(0.0f), ab1 = (f8)(0.0f), ab2 = (f8)(0.0f), ab3 = (f8)(0.0f);

  rq0 = *(const G u32x4 *)xp0; rq1 = *(const G u32x4 *)xp1; rd = xd[0];
  *(LDSP u32x4 *)(p19_256_lds.s.q[0] + lq0) = rq0;
  *(LDSP u32x4 *)(p19_256_lds.s.q[0] + lq1) = rq1;
  p19_256_lds.s.d[0][ld] = rd;
  lbarrier();

  x8_v4i wa0 = __builtin_bit_cast(x8_v4i, ((const G u32x4 *)wrow_a)[0]);
  x8_v4i wa1 = __builtin_bit_cast(x8_v4i, ((const G u32x4 *)wrow_a)[1]);
  x8_v4i wb0 = __builtin_bit_cast(x8_v4i, ((const G u32x4 *)wrow_b)[0]);
  x8_v4i wb1 = __builtin_bit_cast(x8_v4i, ((const G u32x4 *)wrow_b)[1]);
  q6_h4 sha = *(const G q6_h4 *)srow_a;
  q6_h4 shb = *(const G q6_h4 *)srow_b;

  u32 bf = 0u;
  for (u32 kb0 = 0u; kb0 < nb; kb0 += Q6_KB) {
    const int more = kb0 + Q6_KB < nb;
    const u32 s_next = more ? Q6_KB : 0u, w_next = more ? (Q6_KB << 5u) : 0u;
    if (more) {
      rq0 = *(const G u32x4 *)(xp0 + ((kb0 + Q6_KB) << 5u));
      rq1 = *(const G u32x4 *)(xp1 + ((kb0 + Q6_KB) << 5u));
      rd = xd[kb0 + Q6_KB];
    }
    if (rw < rows) {
      const q6_h4 shan = *(const G q6_h4 *)(srow_a + s_next);
      const q6_h4 shbn = *(const G q6_h4 *)(srow_b + s_next);
#pragma unroll
      for (u32 k = 0u; k < Q6_KB; k++) {
        const u32 w_off = (k + 1u < Q6_KB) ? ((k + 1u) << 5u) : w_next;
        const G u32x4 *pa = (const G u32x4 *)(wrow_a + w_off);
        const G u32x4 *pb = (const G u32x4 *)(wrow_b + w_off);
        float wka0 = (float)sha[k], wkb0 = (float)shb[k];
        __asm__ volatile("" : "+v"(wka0), "+v"(wkb0));
        float wka1 = wka0, wkb1 = wkb0;
        __asm__ volatile("" : "+v"(wka1), "+v"(wkb1));

#define P19_256_STEP(J_, AA_, AB_, IS_LAST_) do { \
          const LDSP u8 *_ap = p19_256_lds.s.q[bf] + (16u * (J_) + c) * Q6_QS + (k << 5u); \
          const x8_v4i _a0 = *(const LDSP x8_v4i *)_ap, _a1 = *(const LDSP x8_v4i *)(_ap + 16u); \
          const LDSP f32x4 *_dp = (const LDSP f32x4 *)(p19_256_lds.s.d[bf] + k * Q6_TP + 16u * (J_) + 8u * h); \
          const f32x4 _d0 = _dp[0], _d1 = _dp[1]; \
          v8i _ca = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, _a0, true, wa0, x8z, false); \
          if (IS_LAST_) wa0 = __builtin_bit_cast(x8_v4i, pa[0]); \
          _ca = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, _a1, true, wa1, _ca, false); \
          if (IS_LAST_) wa1 = __builtin_bit_cast(x8_v4i, pa[1]); \
          P19_IU8_ACC(AA_, _ca, wka0, wka1, _d0, _d1); \
          v8i _cb = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, _a0, true, wb0, x8z, false); \
          if (IS_LAST_) wb0 = __builtin_bit_cast(x8_v4i, pb[0]); \
          _cb = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, _a1, true, wb1, _cb, false); \
          if (IS_LAST_) wb1 = __builtin_bit_cast(x8_v4i, pb[1]); \
          P19_IU8_ACC(AB_, _cb, wkb0, wkb1, _d0, _d1); \
        } while (0)

        P19_256_STEP(0u, aa0, ab0, 0);
        P19_256_STEP(1u, aa1, ab1, 0);
        P19_256_STEP(2u, aa2, ab2, 0);
        P19_256_STEP(3u, aa3, ab3, 1);
#undef P19_256_STEP
      }
      sha = shan; shb = shbn;
      wrow_a += Q6_KB * 32u; wrow_b += Q6_KB * 32u;
      srow_a += Q6_KB; srow_b += Q6_KB;
    }
    if (more) {
      *(LDSP u32x4 *)(p19_256_lds.s.q[bf ^ 1u] + lq0) = rq0;
      *(LDSP u32x4 *)(p19_256_lds.s.q[bf ^ 1u] + lq1) = rq1;
      p19_256_lds.s.d[bf ^ 1u][ld] = rd;
    }
    lbarrier();
    bf ^= 1u;
  }

  const float bva = (bias && r_a < rows) ? bias[r_a] : 0.0f;
  const float bvb = (bias && r_b < rows) ? bias[r_b] : 0.0f;
  const u32 r_out = rb + t0;
#define P19_256_EP(J_, AA_, AB_) do { \
    const u32 _h0 = (J_) * 16u; \
    if (_h0 < npp) { \
      const u32 _nh = npp - _h0 < 16u ? npp - _h0 : 16u; \
      if (J_) lbarrier(); \
      _Pragma("unroll") for (u32 _v = 0u; _v < 8u; _v++) { \
        const u32 _pj = 2u * _v + h; \
        if (_pj < _nh) { \
          p19_256_lds.y[_pj][32u * w + c] = (AA_)[_v] + bva; \
          p19_256_lds.y[_pj][32u * w + 16u + c] = (AB_)[_v] + bvb; \
        } \
      } \
      lbarrier(); \
      if (r_out < rows) { \
        for (u32 _pj = 0u; _pj < _nh; _pj++) { \
          const u32 _pid = p0 + _h0 + _pj; \
          float _val = p19_256_lds.y[_pj][t0]; \
          if (!nt_y && res) _val += res[(unsigned long)_pid * rs + r_out]; \
          G float *_dst = y + (unsigned long)_pid * ys + r_out; \
          if (nt_y) __builtin_nontemporal_store(_val, _dst); \
          else *_dst = _val; \
        } \
      } \
    } \
  } while (0)
  P19_256_EP(0u, aa0, ab0); P19_256_EP(1u, aa1, ab1);
  P19_256_EP(2u, aa2, ab2); P19_256_EP(3u, aa3, ab3);
#undef P19_256_EP
}

KERNEL ie_gemm_q8w_256x64_v4(const G u32 *qw, const G f16 *qs, const G u8 *xq, G float *y, u32 rows, u32 nb,
                             const G float *bias, const G float *res, u32 T, u32 xs, u32 ys, u32 rs) {
  p19_256x64_v4_body(qw, qs, xq, y, rows, nb, bias, res, T, xs, ys, rs, 0);
}
KERNEL ie_gemm_q8w_256x64_v4_nt(const G u32 *qw, const G f16 *qs, const G u8 *xq, G float *y, u32 rows, u32 nb,
                                const G float *bias, const G float *res, u32 T, u32 xs, u32 ys, u32 rs) {
  p19_256x64_v4_body(qw, qs, xq, y, rows, nb, bias, res, T, xs, ys, rs, 1);
}

/* -------------------------------------------------------------------------
 * 19A-2: ie_gemm_q8w_128x128_iu8[_nt]
 *   DIRECT-W iu8 (0-ULP exact), 153v / 26s / 22,528 B / w=9 (2 WGs/CU), half W reads, p19_h2 b32 scales.
 * ------------------------------------------------------------------------- */
static LDS union {
  struct {
    u8 q[2][P19_128_TP * P19_128_QS];    /* 20,480 B */
    float d[2][P19_128_KB * P19_128_TP]; /*  2,048 B -> 22,528 B */
  } s;
  float y[32u][128u];                    /* 16,384 B */
} p19_128_lds __attribute__((aligned(16)));

static inline __attribute__((always_inline)) void p19_128x128_iu8_body(
    const G u32 *qw, const G f16 *qs, const G u8 *xq, G float *y, u32 rows, u32 nb,
    const G float *bias, const G float *res, u32 T, u32 xs, u32 ys, u32 rs, const int nt_y) {
  const u32 n_tx = (T + 127u) >> 7u, n_ry = (rows + 127u) >> 7u;
  u32 tx = wgid(), ry = tokid();
  if (n_ry > 1u && n_tx >= 4u) {
    const u32 lin = ry * n_tx + tx;
    const u32 g_band = (nb <= 64u) ? 8u : 4u;
    const u32 blk = g_band * n_tx, b_id = lin / blk, rem = lin - b_id * blk;
    const u32 ry0 = b_id * g_band, g_sz = n_ry - ry0 < g_band ? n_ry - ry0 : g_band;
    ry = ry0 + (rem % g_sz); tx = rem / g_sz;
  }
  const u32 p0 = tx << 7u, rb = ry << 7u;
  if (p0 >= T || rb >= rows) return;
  const u32 npp = T - p0 < 128u ? T - p0 : 128u;
  const u32 t0 = tid(), w = (u32)p19_rfl(t0 >> 5u), l = lane(), h = l >> 4u, c = l & 15u;
  const u32 rw = rb + w * 16u, r_my = rw + c, rr = r_my < rows ? r_my : rows - 1u;
  const G u8 *wrow = (const G u8 *)qw + (unsigned long)rr * nb * 32u;
  const G f16 *srow = qs + (unsigned long)rr * nb;

  const u32 pj0 = t0 >> 2u, o0 = t0 & 3u;
  const G u8 *xp0 = xq + (unsigned long)(p0 + (pj0 < npp ? pj0 : 0u)) * xs + o0 * 16u;
  const u32 lq0 = pj0 * P19_128_QS + o0 * 16u;
  const u32 pj1 = 64u + pj0;
  const G u8 *xp1 = xq + (unsigned long)(p0 + (pj1 < npp ? pj1 : 0u)) * xs + o0 * 16u;
  const u32 lq1 = pj1 * P19_128_QS + o0 * 16u;

  const u32 dk = t0 >> 7u, dj = t0 & 127u, dm = dj & 15u;
  const u32 ld = dk * P19_128_TP + (dj & ~15u) + (dm & 1u) * 8u + (dm >> 1u);
  const G float *xd = (const G float *)(xq + (unsigned long)(p0 + (dj < npp ? dj : 0u)) * xs + 32u * nb) + dk;

  u32x4 rq0, rq1;
  float rd;
  v8i x8z = (v8i)(0);
  __asm__ volatile("" : "+v"(x8z));
  f8 a0 = (f8)(0.0f), a1 = (f8)(0.0f), a2 = (f8)(0.0f), a3 = (f8)(0.0f);
  f8 a4 = (f8)(0.0f), a5 = (f8)(0.0f), a6 = (f8)(0.0f), a7 = (f8)(0.0f);

  rq0 = *(const G u32x4 *)xp0; rq1 = *(const G u32x4 *)xp1; rd = xd[0];
  *(LDSP u32x4 *)(p19_128_lds.s.q[0] + lq0) = rq0;
  *(LDSP u32x4 *)(p19_128_lds.s.q[0] + lq1) = rq1;
  p19_128_lds.s.d[0][ld] = rd;
  lbarrier();

  x8_v4i w0[2], w1[2];
  w0[0] = __builtin_bit_cast(x8_v4i, ((const G u32x4 *)wrow)[0]);
  w1[0] = __builtin_bit_cast(x8_v4i, ((const G u32x4 *)wrow)[1]);
  p19_h2 sh = *(const G p19_h2 *)srow;

  u32 bf = 0u;
  for (u32 kb0 = 0u; kb0 < nb; kb0 += P19_128_KB) {
    const int more = kb0 + P19_128_KB < nb;
    const u32 s_next = more ? P19_128_KB : 0u, w_next = more ? (P19_128_KB << 5u) : 0u;
    if (more) {
      rq0 = *(const G u32x4 *)(xp0 + ((kb0 + P19_128_KB) << 5u));
      rq1 = *(const G u32x4 *)(xp1 + ((kb0 + P19_128_KB) << 5u));
      rd = xd[kb0 + P19_128_KB];
    }
    if (rw < rows) {
      float wd0 = (float)sh[0], wd1 = (float)sh[1];
      __asm__ volatile("" : "+v"(wd0), "+v"(wd1));
      const float wda[2] = {wd0, wd1};
      sh = *(const G p19_h2 *)(srow + s_next);
#pragma unroll
      for (u32 k = 0u; k < P19_128_KB; k++) {
        const u32 sc = k & 1u, sn = sc ^ 1u;
        const u32 w_off = (k + 1u < P19_128_KB) ? ((k + 1u) << 5u) : w_next;
        const G u32x4 *p = (const G u32x4 *)(wrow + w_off);
        w0[sn] = __builtin_bit_cast(x8_v4i, p[0]);
        w1[sn] = __builtin_bit_cast(x8_v4i, p[1]);
        const float wdk0 = wda[k];
        float wdk1 = wdk0;
        __asm__ volatile("" : "+v"(wdk1));
#define P19_128_STEP(J_, A_) do { \
          const LDSP u8 *_ap = p19_128_lds.s.q[bf] + (16u * (J_) + c) * P19_128_QS + (k << 5u); \
          const x8_v4i _a0 = *(const LDSP x8_v4i *)_ap, _a1 = *(const LDSP x8_v4i *)(_ap + 16u); \
          const LDSP f32x4 *_dp = (const LDSP f32x4 *)(p19_128_lds.s.d[bf] + k * P19_128_TP + 16u * (J_) + 8u * h); \
          const f32x4 _d0 = _dp[0], _d1 = _dp[1]; \
          v8i _cc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, _a0, true, w0[sc], x8z, false); \
          _cc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, _a1, true, w1[sc], _cc, false); \
          P19_IU8_ACC(A_, _cc, wdk0, wdk1, _d0, _d1); \
        } while (0)
        P19_128_STEP(0u, a0); P19_128_STEP(1u, a1); P19_128_STEP(2u, a2); P19_128_STEP(3u, a3);
        P19_128_STEP(4u, a4); P19_128_STEP(5u, a5); P19_128_STEP(6u, a6); P19_128_STEP(7u, a7);
#undef P19_128_STEP
      }
      wrow += P19_128_KB * 32u; srow += P19_128_KB;
    }
    if (more) {
      *(LDSP u32x4 *)(p19_128_lds.s.q[bf ^ 1u] + lq0) = rq0;
      *(LDSP u32x4 *)(p19_128_lds.s.q[bf ^ 1u] + lq1) = rq1;
      p19_128_lds.s.d[bf ^ 1u][ld] = rd;
    }
    lbarrier();
    bf ^= 1u;
  }

  const float bv = (bias && r_my < rows) ? bias[r_my] : 0.0f;
  const u32 col_w = (w & 3u) * 32u + l, r_out = rb + col_w, half_w = w >> 2u;
#define P19_128_EP(HP_, A0_, A1_) do { \
    const u32 _h0 = (HP_) * 32u; \
    if (_h0 < npp) { \
      const u32 _nh = npp - _h0 < 32u ? npp - _h0 : 32u; \
      if (HP_) lbarrier(); \
      _Pragma("unroll") for (u32 _v = 0u; _v < 8u; _v++) { \
        const u32 _p0 = 2u * _v + h, _p1 = 16u + _p0; \
        if (_p0 < _nh) p19_128_lds.y[_p0][16u * w + c] = (A0_)[_v] + bv; \
        if (_p1 < _nh) p19_128_lds.y[_p1][16u * w + c] = (A1_)[_v] + bv; \
      } \
      lbarrier(); \
      if (r_out < rows) { \
        for (u32 _pj = half_w; _pj < _nh; _pj += 2u) { \
          const u32 _pid = p0 + _h0 + _pj; \
          float _val = p19_128_lds.y[_pj][col_w]; \
          if (!nt_y && res) _val += res[(unsigned long)_pid * rs + r_out]; \
          G float *_dst = y + (unsigned long)_pid * ys + r_out; \
          if (nt_y) __builtin_nontemporal_store(_val, _dst); \
          else *_dst = _val; \
        } \
      } \
    } \
  } while (0)
  P19_128_EP(0u, a0, a1); P19_128_EP(1u, a2, a3); P19_128_EP(2u, a4, a5); P19_128_EP(3u, a6, a7);
#undef P19_128_EP
}

KERNEL ie_gemm_q8w_128x128_iu8(const G u32 *qw, const G f16 *qs, const G u8 *xq, G float *y, u32 rows, u32 nb,
                               const G float *bias, const G float *res, u32 T, u32 xs, u32 ys, u32 rs) {
  p19_128x128_iu8_body(qw, qs, xq, y, rows, nb, bias, res, T, xs, ys, rs, 0);
}
KERNEL ie_gemm_q8w_128x128_iu8_nt(const G u32 *qw, const G f16 *qs, const G u8 *xq, G float *y, u32 rows, u32 nb,
                                  const G float *bias, const G float *res, u32 T, u32 xs, u32 ys, u32 rs) {
  p19_128x128_iu8_body(qw, qs, xq, y, rows, nb, bias, res, T, xs, ys, rs, 1);
}

/* -------------------------------------------------------------------------
 * 19B-1: ie_gemm_x8_gul_wl64_iu8
 *   Native iu8 LPT tsz=64 KB=4 gate/up+SwiGLU+Q8: 115v / 34s / 20,480 B / w=12 (3 WGs/CU!).
 * ------------------------------------------------------------------------- */
static LDS union {
  struct {
    u8 q[2][Q6_TP * Q6_QS];    /* 18,432 B */
    float d[2][Q6_KB * Q6_TP]; /*  2,048 B -> 20,480 B */
  } s;
  float y[32u][128u];          /* 16,384 B */
} p19_gul64_lds __attribute__((aligned(16)));

KERNEL ie_gemm_x8_gul_wl64_iu8(const G u32 *qw0, const G u16 *qs0, const G u8 *X, G u8 *MQ, u32 eff, u32 nb,
                               const G u32 *list, const G u32 *offs, const G u32 *tiles, const G u32 *ntiles,
                               u32 qwn, u32 qsn, u32 xs, u32 qstr, u32 xdiv, u32 kind) {
  const u32 tid_wl = tokid();
  if (tid_wl >= ntiles[0]) return;
  const u32 rb = wgid() * 64u;
  if (rb >= eff) return;
  const u32 e = tiles[2u * tid_wl] & 0x7FFFFFFFu;
  const u32 pb = tiles[2u * tid_wl + 1u];
  const u32 p1 = offs[e + 1u];
  const u32 npp = p1 - pb < Q6_TP ? p1 - pb : Q6_TP;
  const int do_hi = (npp > 32u);

  const u32 t0 = tid(), w = (u32)p19_rfl(t0 >> 5u), l = lane(), h = l >> 4u, c = l & 15u;
  const u32 rw = (w >= 4u ? eff : 0u) + rb + (w & 3u) * 16u;
  const u32 tiled = kind == IE_KIND_Q8T;
  const u32 wst = tiled ? 512u : 32u, sst = tiled ? 16u : 1u;
  const G u8 *qw = (const G u8 *)(qw0 + (unsigned long)e * qwn);
  const G f16 *qs = (const G f16 *)(qs0 + (unsigned long)e * qsn);
  const u32 rr = rw + c;
  const unsigned long bi = tiled ? (unsigned long)(rr >> 4u) * nb * 16u + (rr & 15u) : (unsigned long)rr * nb;
  const G u8 *wrow = qw + bi * 32u;
  const G f16 *srow = qs + bi;

  const u32 pj0 = t0 >> 3u, o0 = t0 & 7u;
  const u32 pid0 = list[pb + (pj0 < npp ? pj0 : 0u)];
  const G u8 *xp0 = X + (unsigned long)(pid0 / xdiv) * xs + o0 * 16u;
  const u32 lq0 = pj0 * Q6_QS + o0 * 16u;
  const u32 pj1 = 32u + pj0;
  const u32 pid1 = list[pb + (pj1 < npp ? pj1 : 0u)];
  const G u8 *xp1 = X + (unsigned long)(pid1 / xdiv) * xs + o0 * 16u;
  const u32 lq1 = pj1 * Q6_QS + o0 * 16u;

  const u32 dk = t0 >> 6u, dj = t0 & 63u, dm = dj & 15u;
  const u32 ld = dk * Q6_TP + (dj & ~15u) + (dm & 1u) * 8u + (dm >> 1u);
  const u32 pid_d = list[pb + (dj < npp ? dj : 0u)];
  const G float *xd = (const G float *)(X + (unsigned long)(pid_d / xdiv) * xs + 32u * nb) + dk;

  u32x4 rq0, rq1;
  float rd;
  v8i x8z = (v8i)(0);
  __asm__ volatile("" : "+v"(x8z));
  f8 a0 = (f8)(0.0f), a1 = (f8)(0.0f), a2 = (f8)(0.0f), a3 = (f8)(0.0f);

  rq0 = *(const G u32x4 *)xp0;
  if (do_hi) rq1 = *(const G u32x4 *)xp1;
  rd = xd[0];
  *(LDSP u32x4 *)(p19_gul64_lds.s.q[0] + lq0) = rq0;
  if (do_hi) *(LDSP u32x4 *)(p19_gul64_lds.s.q[0] + lq1) = rq1;
  p19_gul64_lds.s.d[0][ld] = rd;
  lbarrier();

  x8_v4i w0[2], w1[2];
  f16 wd[2];
  w0[0] = __builtin_bit_cast(x8_v4i, ((const G u32x4 *)wrow)[0]);
  w1[0] = __builtin_bit_cast(x8_v4i, ((const G u32x4 *)wrow)[1]);
  wd[0] = srow[0];

  u32 bf = 0u;
  for (u32 kb0 = 0u; kb0 < nb; kb0 += Q6_KB) {
    const int more = kb0 + Q6_KB < nb;
    const u32 w_next = more ? (Q6_KB * wst) : 0u, s_next = more ? (Q6_KB * sst) : 0u;
    if (more) {
      rq0 = *(const G u32x4 *)(xp0 + ((kb0 + Q6_KB) << 5u));
      if (do_hi) rq1 = *(const G u32x4 *)(xp1 + ((kb0 + Q6_KB) << 5u));
      rd = xd[kb0 + Q6_KB];
    }
#pragma unroll
    for (u32 k = 0u; k < Q6_KB; k++) {
      const u32 sc = k & 1u, sn = sc ^ 1u;
      const u32 w_off = (k + 1u < Q6_KB) ? ((k + 1u) * wst) : w_next;
      const u32 s_off = (k + 1u < Q6_KB) ? ((k + 1u) * sst) : s_next;
      const G u32x4 *p = (const G u32x4 *)(wrow + w_off);
      w0[sn] = __builtin_bit_cast(x8_v4i, p[0]);
      w1[sn] = __builtin_bit_cast(x8_v4i, p[1]);
      wd[sn] = srow[s_off];
      float wdk0 = (float)wd[sc];
      __asm__ volatile("" : "+v"(wdk0));
      float wdk1 = wdk0;
      __asm__ volatile("" : "+v"(wdk1));
#define P19_GUL64_STEP(J_, A_) do { \
        const LDSP u8 *_ap = p19_gul64_lds.s.q[bf] + (16u * (J_) + c) * Q6_QS + (k << 5u); \
        const x8_v4i _a0 = *(const LDSP x8_v4i *)_ap, _a1 = *(const LDSP x8_v4i *)(_ap + 16u); \
        const LDSP f32x4 *_dp = (const LDSP f32x4 *)(p19_gul64_lds.s.d[bf] + k * Q6_TP + 16u * (J_) + 8u * h); \
        const f32x4 _d0 = _dp[0], _d1 = _dp[1]; \
        v8i _cc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, _a0, true, w0[sc], x8z, false); \
        _cc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, _a1, true, w1[sc], _cc, false); \
        P19_IU8_ACC(A_, _cc, wdk0, wdk1, _d0, _d1); \
        __asm__ volatile("" : "+v"(A_)); \
      } while (0)
      P19_GUL64_STEP(0u, a0); P19_GUL64_STEP(1u, a1);
      if (do_hi) { P19_GUL64_STEP(2u, a2); P19_GUL64_STEP(3u, a3); }
#undef P19_GUL64_STEP
    }
    wrow += Q6_KB * wst; srow += Q6_KB * sst;
    if (more) {
      *(LDSP u32x4 *)(p19_gul64_lds.s.q[bf ^ 1u] + lq0) = rq0;
      if (do_hi) *(LDSP u32x4 *)(p19_gul64_lds.s.q[bf ^ 1u] + lq1) = rq1;
      p19_gul64_lds.s.d[bf ^ 1u][ld] = rd;
    }
    lbarrier();
    bf ^= 1u;
  }

  const u32 blk = w & 1u, wtok = w >> 1u, b_idx = (rb >> 5u) + blk, nb_eff = eff >> 5u;
  const u32 n0 = npp < 32u ? npp : 32u;
#pragma unroll
  for (u32 v = 0u; v < 8u; v++) {
    const u32 p0_o = 2u * v + h, p1_o = 16u + p0_o;
    if (p0_o < n0) p19_gul64_lds.y[p0_o][16u * w + c] = a0[v];
    if (p1_o < n0) p19_gul64_lds.y[p1_o][16u * w + c] = a1[v];
  }
  lbarrier();
  for (u32 pj_o = wtok; pj_o < n0; pj_o += 4u) {
    const u32 pid = list[pb + pj_o];
    const float g = p19_gul64_lds.y[pj_o][32u * blk + l];
    const float u = p19_gul64_lds.y[pj_o][64u + 32u * blk + l];
    quant_wave(p17_fast_silu(g) * u, b_idx, MQ + (unsigned long)pid * qstr, nb_eff);
  }
  if (do_hi) {
    const u32 n1 = npp - 32u;
    lbarrier();
#pragma unroll
    for (u32 v = 0u; v < 8u; v++) {
      const u32 p0_o = 2u * v + h, p1_o = 16u + p0_o;
      if (p0_o < n1) p19_gul64_lds.y[p0_o][16u * w + c] = a2[v];
      if (p1_o < n1) p19_gul64_lds.y[p1_o][16u * w + c] = a3[v];
    }
    lbarrier();
    for (u32 pj_o = wtok; pj_o < n1; pj_o += 4u) {
      const u32 pid = list[pb + 32u + pj_o];
      const float g = p19_gul64_lds.y[pj_o][32u * blk + l];
      const float u = p19_gul64_lds.y[pj_o][64u + 32u * blk + l];
      quant_wave(p17_fast_silu(g) * u, b_idx, MQ + (unsigned long)pid * qstr, nb_eff);
    }
  }
}

/* -------------------------------------------------------------------------
 * 19B-2: ie_gemm_x8_gul_wl128_iu8
 *   Native iu8 LPT tsz=128 KB=2: 153v / 34s / 22,528 B / w=9 (2 WGs/CU), 2x fewer W loads, 4-tier skip.
 * ------------------------------------------------------------------------- */
static LDS union {
  struct {
    u8 q[2][P19_128_TP * P19_128_QS];    /* 20,480 B */
    float d[2][P19_128_KB * P19_128_TP]; /*  2,048 B -> 22,528 B */
  } s;
  float y[32u][128u];                    /* 16,384 B */
} p19_gul128_lds __attribute__((aligned(16)));

KERNEL ie_gemm_x8_gul_wl128_iu8(const G u32 *qw0, const G u16 *qs0, const G u8 *X, G u8 *MQ, u32 eff, u32 nb,
                                const G u32 *list, const G u32 *offs, const G u32 *tiles, const G u32 *ntiles,
                                u32 qwn, u32 qsn, u32 xs, u32 qstr, u32 xdiv, u32 kind) {
  const u32 tid_wl = tokid();
  if (tid_wl >= ntiles[0]) return;
  const u32 rb = wgid() * 64u;
  if (rb >= eff) return;
  const u32 e = tiles[2u * tid_wl] & 0x7FFFFFFFu;
  const u32 pb = tiles[2u * tid_wl + 1u];
  const u32 p1 = offs[e + 1u];
  const u32 npp = p1 - pb < 128u ? p1 - pb : 128u;
  const int do_32 = (npp > 32u), do_64 = (npp > 64u), do_96 = (npp > 96u);

  const u32 t0 = tid(), w = (u32)p19_rfl(t0 >> 5u), l = lane(), h = l >> 4u, c = l & 15u;
  const u32 rw = (w >= 4u ? eff : 0u) + rb + (w & 3u) * 16u;
  const u32 tiled = kind == IE_KIND_Q8T;
  const u32 wst = tiled ? 512u : 32u, sst = tiled ? 16u : 1u;
  const G u8 *qw = (const G u8 *)(qw0 + (unsigned long)e * qwn);
  const G f16 *qs = (const G f16 *)(qs0 + (unsigned long)e * qsn);
  const u32 rr = rw + c;
  const unsigned long bi = tiled ? (unsigned long)(rr >> 4u) * nb * 16u + (rr & 15u) : (unsigned long)rr * nb;
  const G u8 *wrow = qw + bi * 32u;
  const G f16 *srow = qs + bi;

  const u32 pj0 = t0 >> 2u, o0 = t0 & 3u;
  const u32 pid0 = list[pb + (pj0 < npp ? pj0 : 0u)];
  const G u8 *xp0 = X + (unsigned long)(pid0 / xdiv) * xs + o0 * 16u;
  const u32 lq0 = pj0 * P19_128_QS + o0 * 16u;
  const u32 pj1 = 64u + pj0;
  const u32 pid1 = list[pb + (pj1 < npp ? pj1 : 0u)];
  const G u8 *xp1 = X + (unsigned long)(pid1 / xdiv) * xs + o0 * 16u;
  const u32 lq1 = pj1 * P19_128_QS + o0 * 16u;

  const u32 dk = t0 >> 7u, dj = t0 & 127u, dm = dj & 15u;
  const u32 ld = dk * P19_128_TP + (dj & ~15u) + (dm & 1u) * 8u + (dm >> 1u);
  const u32 pid_d = list[pb + (dj < npp ? dj : 0u)];
  const G float *xd = (const G float *)(X + (unsigned long)(pid_d / xdiv) * xs + 32u * nb) + dk;

  u32x4 rq0, rq1;
  float rd;
  v8i x8z = (v8i)(0);
  __asm__ volatile("" : "+v"(x8z));
  f8 a0 = (f8)(0.0f), a1 = (f8)(0.0f), a2 = (f8)(0.0f), a3 = (f8)(0.0f);
  f8 a4 = (f8)(0.0f), a5 = (f8)(0.0f), a6 = (f8)(0.0f), a7 = (f8)(0.0f);

  rq0 = *(const G u32x4 *)xp0;
  if (do_64) rq1 = *(const G u32x4 *)xp1;
  rd = xd[0];
  *(LDSP u32x4 *)(p19_gul128_lds.s.q[0] + lq0) = rq0;
  if (do_64) *(LDSP u32x4 *)(p19_gul128_lds.s.q[0] + lq1) = rq1;
  p19_gul128_lds.s.d[0][ld] = rd;
  lbarrier();

  x8_v4i w0[2], w1[2];
  f16 wd[2];
  w0[0] = __builtin_bit_cast(x8_v4i, ((const G u32x4 *)wrow)[0]);
  w1[0] = __builtin_bit_cast(x8_v4i, ((const G u32x4 *)wrow)[1]);
  wd[0] = srow[0];

  u32 bf = 0u;
  for (u32 kb0 = 0u; kb0 < nb; kb0 += P19_128_KB) {
    const int more = kb0 + P19_128_KB < nb;
    const u32 w_next = more ? (P19_128_KB * wst) : 0u, s_next = more ? (P19_128_KB * sst) : 0u;
    if (more) {
      rq0 = *(const G u32x4 *)(xp0 + ((kb0 + P19_128_KB) << 5u));
      if (do_64) rq1 = *(const G u32x4 *)(xp1 + ((kb0 + P19_128_KB) << 5u));
      rd = xd[kb0 + P19_128_KB];
    }
#pragma unroll
    for (u32 k = 0u; k < P19_128_KB; k++) {
      const u32 sc = k & 1u, sn = sc ^ 1u;
      const u32 w_off = (k + 1u < P19_128_KB) ? ((k + 1u) * wst) : w_next;
      const u32 s_off = (k + 1u < P19_128_KB) ? ((k + 1u) * sst) : s_next;
      const G u32x4 *p = (const G u32x4 *)(wrow + w_off);
      w0[sn] = __builtin_bit_cast(x8_v4i, p[0]);
      w1[sn] = __builtin_bit_cast(x8_v4i, p[1]);
      wd[sn] = srow[s_off];
      float wdk0 = (float)wd[sc];
      __asm__ volatile("" : "+v"(wdk0));
      float wdk1 = wdk0;
      __asm__ volatile("" : "+v"(wdk1));
#define P19_GUL128_STEP(J_, A_) do { \
        const LDSP u8 *_ap = p19_gul128_lds.s.q[bf] + (16u * (J_) + c) * P19_128_QS + (k << 5u); \
        const x8_v4i _a0 = *(const LDSP x8_v4i *)_ap, _a1 = *(const LDSP x8_v4i *)(_ap + 16u); \
        const LDSP f32x4 *_dp = (const LDSP f32x4 *)(p19_gul128_lds.s.d[bf] + k * P19_128_TP + 16u * (J_) + 8u * h); \
        const f32x4 _d0 = _dp[0], _d1 = _dp[1]; \
        v8i _cc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, _a0, true, w0[sc], x8z, false); \
        _cc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, _a1, true, w1[sc], _cc, false); \
        P19_IU8_ACC(A_, _cc, wdk0, wdk1, _d0, _d1); \
        __asm__ volatile("" : "+v"(A_)); \
      } while (0)
      P19_GUL128_STEP(0u, a0); P19_GUL128_STEP(1u, a1);
      if (do_32) { P19_GUL128_STEP(2u, a2); P19_GUL128_STEP(3u, a3); }
      if (do_64) { P19_GUL128_STEP(4u, a4); P19_GUL128_STEP(5u, a5); }
      if (do_96) { P19_GUL128_STEP(6u, a6); P19_GUL128_STEP(7u, a7); }
#undef P19_GUL128_STEP
    }
    wrow += P19_128_KB * wst; srow += P19_128_KB * sst;
    if (more) {
      *(LDSP u32x4 *)(p19_gul128_lds.s.q[bf ^ 1u] + lq0) = rq0;
      if (do_64) *(LDSP u32x4 *)(p19_gul128_lds.s.q[bf ^ 1u] + lq1) = rq1;
      p19_gul128_lds.s.d[bf ^ 1u][ld] = rd;
    }
    lbarrier();
    bf ^= 1u;
  }

  const u32 blk = w & 1u, wtok = w >> 1u, b_idx = (rb >> 5u) + blk, nb_eff = eff >> 5u;
#define P19_GUL128_EP(HP_, A0_, A1_) do { \
    const u32 _h0 = (HP_) * 32u; \
    if (_h0 < npp) { \
      const u32 _nh = npp - _h0 < 32u ? npp - _h0 : 32u; \
      if (HP_) lbarrier(); \
      _Pragma("unroll") for (u32 _v = 0u; _v < 8u; _v++) { \
        const u32 _p0 = 2u * _v + h, _p1 = 16u + _p0; \
        if (_p0 < _nh) p19_gul128_lds.y[_p0][16u * w + c] = (A0_)[_v]; \
        if (_p1 < _nh) p19_gul128_lds.y[_p1][16u * w + c] = (A1_)[_v]; \
      } \
      lbarrier(); \
      for (u32 _pj = wtok; _pj < _nh; _pj += 4u) { \
        const u32 _pid = list[pb + _h0 + _pj]; \
        const float _g = p19_gul128_lds.y[_pj][32u * blk + l]; \
        const float _u = p19_gul128_lds.y[_pj][64u + 32u * blk + l]; \
        quant_wave(p17_fast_silu(_g) * _u, b_idx, MQ + (unsigned long)_pid * qstr, nb_eff); \
      } \
    } \
  } while (0)
  P19_GUL128_EP(0u, a0, a1); P19_GUL128_EP(1u, a2, a3);
  P19_GUL128_EP(2u, a4, a5); P19_GUL128_EP(3u, a6, a7);
#undef P19_GUL128_EP
}

/* -------------------------------------------------------------------------
 * 19C-1: ie_gemm_x8_f16w_wl64_iu8[_nt]
 *   Native iu8 LPT tsz=64 KB=4 MoE down: 115v / 34s / 20,480 B / w=12 (3 WGs/CU!), 256B NT Y.
 * ------------------------------------------------------------------------- */
static LDS union {
  struct {
    u8 q[2][Q6_TP * Q6_QS];    /* 18,432 B */
    float d[2][Q6_KB * Q6_TP]; /*  2,048 B -> 20,480 B */
  } s;
  f16 y[32u][128u];            /*  8,192 B */
} p19_dn64_lds __attribute__((aligned(16)));

static inline __attribute__((always_inline)) void p19_dn64_body(
    const G u32 *qw0, const G u16 *qs0, const G u8 *X, G u8 *Y, u32 rows, u32 nb,
    const G u32 *list, const G u32 *offs, const G u32 *tiles, const G u32 *ntiles,
    u32 qwn, u32 qsn, u32 xs, u32 ys, u32 xdiv, u32 kind, const int nt_y) {
  const u32 tid_wl = tokid();
  if (tid_wl >= ntiles[0]) return;
  const u32 rb = wgid() * 128u;
  if (rb >= rows) return;
  const u32 e = tiles[2u * tid_wl] & 0x7FFFFFFFu;
  const u32 pb = tiles[2u * tid_wl + 1u];
  const u32 p1 = offs[e + 1u];
  const u32 npp = p1 - pb < Q6_TP ? p1 - pb : Q6_TP;
  const int do_hi = (npp > 32u);

  const u32 t0 = tid(), w = (u32)p19_rfl(t0 >> 5u), l = lane(), h = l >> 4u, c = l & 15u;
  const u32 rw = rb + w * 16u;
  const u32 tiled = kind == IE_KIND_Q8T;
  const u32 wst = tiled ? 512u : 32u, sst = tiled ? 16u : 1u;
  const G u8 *qw = (const G u8 *)(qw0 + (unsigned long)e * qwn);
  const G f16 *qs = (const G f16 *)(qs0 + (unsigned long)e * qsn);
  const u32 r_my = rw + c, rr = r_my < rows ? r_my : rows - 1u;
  const unsigned long bi = tiled ? (unsigned long)(rr >> 4u) * nb * 16u + (rr & 15u) : (unsigned long)rr * nb;
  const G u8 *wrow = qw + bi * 32u;
  const G f16 *srow = qs + bi;

  const u32 pj0 = t0 >> 3u, o0 = t0 & 7u;
  const u32 pid0 = list[pb + (pj0 < npp ? pj0 : 0u)];
  const G u8 *xp0 = X + (unsigned long)(pid0 / xdiv) * xs + o0 * 16u;
  const u32 lq0 = pj0 * Q6_QS + o0 * 16u;
  const u32 pj1 = 32u + pj0;
  const u32 pid1 = list[pb + (pj1 < npp ? pj1 : 0u)];
  const G u8 *xp1 = X + (unsigned long)(pid1 / xdiv) * xs + o0 * 16u;
  const u32 lq1 = pj1 * Q6_QS + o0 * 16u;

  const u32 dk = t0 >> 6u, dj = t0 & 63u, dm = dj & 15u;
  const u32 ld = dk * Q6_TP + (dj & ~15u) + (dm & 1u) * 8u + (dm >> 1u);
  const u32 pid_d = list[pb + (dj < npp ? dj : 0u)];
  const G float *xd = (const G float *)(X + (unsigned long)(pid_d / xdiv) * xs + 32u * nb) + dk;

  u32x4 rq0, rq1;
  float rd;
  v8i x8z = (v8i)(0);
  __asm__ volatile("" : "+v"(x8z));
  f8 a0 = (f8)(0.0f), a1 = (f8)(0.0f), a2 = (f8)(0.0f), a3 = (f8)(0.0f);

  rq0 = *(const G u32x4 *)xp0;
  if (do_hi) rq1 = *(const G u32x4 *)xp1;
  rd = xd[0];
  *(LDSP u32x4 *)(p19_dn64_lds.s.q[0] + lq0) = rq0;
  if (do_hi) *(LDSP u32x4 *)(p19_dn64_lds.s.q[0] + lq1) = rq1;
  p19_dn64_lds.s.d[0][ld] = rd;
  lbarrier();

  x8_v4i w0[2], w1[2];
  f16 wd[2];
  w0[0] = __builtin_bit_cast(x8_v4i, ((const G u32x4 *)wrow)[0]);
  w1[0] = __builtin_bit_cast(x8_v4i, ((const G u32x4 *)wrow)[1]);
  wd[0] = srow[0];

  u32 bf = 0u;
  for (u32 kb0 = 0u; kb0 < nb; kb0 += Q6_KB) {
    const int more = kb0 + Q6_KB < nb;
    const u32 w_next = more ? (Q6_KB * wst) : 0u, s_next = more ? (Q6_KB * sst) : 0u;
    if (more) {
      rq0 = *(const G u32x4 *)(xp0 + ((kb0 + Q6_KB) << 5u));
      if (do_hi) rq1 = *(const G u32x4 *)(xp1 + ((kb0 + Q6_KB) << 5u));
      rd = xd[kb0 + Q6_KB];
    }
    if (rw < rows) {
#pragma unroll
      for (u32 k = 0u; k < Q6_KB; k++) {
        const u32 sc = k & 1u, sn = sc ^ 1u;
        const u32 w_off = (k + 1u < Q6_KB) ? ((k + 1u) * wst) : w_next;
        const u32 s_off = (k + 1u < Q6_KB) ? ((k + 1u) * sst) : s_next;
        const G u32x4 *p = (const G u32x4 *)(wrow + w_off);
        w0[sn] = __builtin_bit_cast(x8_v4i, p[0]);
        w1[sn] = __builtin_bit_cast(x8_v4i, p[1]);
        wd[sn] = srow[s_off];
        float wdk0 = (float)wd[sc];
        __asm__ volatile("" : "+v"(wdk0));
        float wdk1 = wdk0;
        __asm__ volatile("" : "+v"(wdk1));
#define P19_DN64_STEP(J_, A_) do { \
          const LDSP u8 *_ap = p19_dn64_lds.s.q[bf] + (16u * (J_) + c) * Q6_QS + (k << 5u); \
          const x8_v4i _a0 = *(const LDSP x8_v4i *)_ap, _a1 = *(const LDSP x8_v4i *)(_ap + 16u); \
          const LDSP f32x4 *_dp = (const LDSP f32x4 *)(p19_dn64_lds.s.d[bf] + k * Q6_TP + 16u * (J_) + 8u * h); \
          const f32x4 _d0 = _dp[0], _d1 = _dp[1]; \
          v8i _cc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, _a0, true, w0[sc], x8z, false); \
          _cc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, _a1, true, w1[sc], _cc, false); \
          P19_IU8_ACC(A_, _cc, wdk0, wdk1, _d0, _d1); \
          __asm__ volatile("" : "+v"(A_)); \
        } while (0)
        P19_DN64_STEP(0u, a0); P19_DN64_STEP(1u, a1);
        if (do_hi) { P19_DN64_STEP(2u, a2); P19_DN64_STEP(3u, a3); }
#undef P19_DN64_STEP
      }
      wrow += Q6_KB * wst; srow += Q6_KB * sst;
    }
    if (more) {
      *(LDSP u32x4 *)(p19_dn64_lds.s.q[bf ^ 1u] + lq0) = rq0;
      if (do_hi) *(LDSP u32x4 *)(p19_dn64_lds.s.q[bf ^ 1u] + lq1) = rq1;
      p19_dn64_lds.s.d[bf ^ 1u][ld] = rd;
    }
    lbarrier();
    bf ^= 1u;
  }

  const u32 c4 = l * 4u, r_out4 = rb + c4;
  const u32 n0 = npp < 32u ? npp : 32u;
#pragma unroll
  for (u32 v = 0u; v < 8u; v++) {
    const u32 p0_o = 2u * v + h, p1_o = 16u + p0_o;
    if (p0_o < n0) p19_dn64_lds.y[p0_o][16u * w + c] = (f16)__builtin_fminf(__builtin_fmaxf(a0[v], -65504.0f), 65504.0f);
    if (p1_o < n0) p19_dn64_lds.y[p1_o][16u * w + c] = (f16)__builtin_fminf(__builtin_fmaxf(a1[v], -65504.0f), 65504.0f);
  }
  lbarrier();
  if (r_out4 < rows) {
    for (u32 pj_o = w; pj_o < n0; pj_o += 8u) {
      const u32 pid = list[pb + pj_o];
      G dwf17_h4 *dst = (G dwf17_h4 *)((G f16 *)(Y + (unsigned long)pid * ys) + r_out4);
      const dwf17_h4 v4 = *(const LDSP dwf17_h4 *)&p19_dn64_lds.y[pj_o][c4];
      if (nt_y) __builtin_nontemporal_store(v4, dst);
      else *dst = v4;
    }
  }
  if (do_hi) {
    const u32 n1 = npp - 32u;
    lbarrier();
#pragma unroll
    for (u32 v = 0u; v < 8u; v++) {
      const u32 p0_o = 2u * v + h, p1_o = 16u + p0_o;
      if (p0_o < n1) p19_dn64_lds.y[p0_o][16u * w + c] = (f16)__builtin_fminf(__builtin_fmaxf(a2[v], -65504.0f), 65504.0f);
      if (p1_o < n1) p19_dn64_lds.y[p1_o][16u * w + c] = (f16)__builtin_fminf(__builtin_fmaxf(a3[v], -65504.0f), 65504.0f);
    }
    lbarrier();
    if (r_out4 < rows) {
      for (u32 pj_o = w; pj_o < n1; pj_o += 8u) {
        const u32 pid = list[pb + 32u + pj_o];
        G dwf17_h4 *dst = (G dwf17_h4 *)((G f16 *)(Y + (unsigned long)pid * ys) + r_out4);
        const dwf17_h4 v4 = *(const LDSP dwf17_h4 *)&p19_dn64_lds.y[pj_o][c4];
        if (nt_y) __builtin_nontemporal_store(v4, dst);
        else *dst = v4;
      }
    }
  }
}

KERNEL ie_gemm_x8_f16w_wl64_iu8(const G u32 *qw0, const G u16 *qs0, const G u8 *X, G u8 *Y, u32 rows, u32 nb,
                                const G u32 *list, const G u32 *offs, const G u32 *tiles, const G u32 *ntiles,
                                u32 qwn, u32 qsn, u32 xs, u32 ys, u32 xdiv, u32 kind) {
  p19_dn64_body(qw0, qs0, X, Y, rows, nb, list, offs, tiles, ntiles, qwn, qsn, xs, ys, xdiv, kind, 0);
}
KERNEL ie_gemm_x8_f16w_wl64_iu8_nt(const G u32 *qw0, const G u16 *qs0, const G u8 *X, G u8 *Y, u32 rows, u32 nb,
                                   const G u32 *list, const G u32 *offs, const G u32 *tiles, const G u32 *ntiles,
                                   u32 qwn, u32 qsn, u32 xs, u32 ys, u32 xdiv, u32 kind) {
  p19_dn64_body(qw0, qs0, X, Y, rows, nb, list, offs, tiles, ntiles, qwn, qsn, xs, ys, xdiv, kind, 1);
}

/* -------------------------------------------------------------------------
 * 19C-2: ie_gemm_x8_f16w_wl128_iu8[_nt]
 *   Native iu8 LPT tsz=128 KB=2 MoE down: 157v / 38s / 22,528 B / w=9 (2 WGs/CU), 2x fewer W loads.
 * ------------------------------------------------------------------------- */
static LDS union {
  struct {
    u8 q[2][P19_128_TP * P19_128_QS];    /* 20,480 B */
    float d[2][P19_128_KB * P19_128_TP]; /*  2,048 B -> 22,528 B */
  } s;
  f16 y[32u][128u];                      /*  8,192 B */
} p19_dn128_lds __attribute__((aligned(16)));

static inline __attribute__((always_inline)) void p19_dn128_body(
    const G u32 *qw0, const G u16 *qs0, const G u8 *X, G u8 *Y, u32 rows, u32 nb,
    const G u32 *list, const G u32 *offs, const G u32 *tiles, const G u32 *ntiles,
    u32 qwn, u32 qsn, u32 xs, u32 ys, u32 xdiv, u32 kind, const int nt_y) {
  const u32 tid_wl = tokid();
  if (tid_wl >= ntiles[0]) return;
  const u32 rb = wgid() * 128u;
  if (rb >= rows) return;
  const u32 e = tiles[2u * tid_wl] & 0x7FFFFFFFu;
  const u32 pb = tiles[2u * tid_wl + 1u];
  const u32 p1 = offs[e + 1u];
  const u32 npp = p1 - pb < 128u ? p1 - pb : 128u;
  const int do_32 = (npp > 32u), do_64 = (npp > 64u), do_96 = (npp > 96u);

  const u32 t0 = tid(), w = (u32)p19_rfl(t0 >> 5u), l = lane(), h = l >> 4u, c = l & 15u;
  const u32 rw = rb + w * 16u;
  const u32 tiled = kind == IE_KIND_Q8T;
  const u32 wst = tiled ? 512u : 32u, sst = tiled ? 16u : 1u;
  const G u8 *qw = (const G u8 *)(qw0 + (unsigned long)e * qwn);
  const G f16 *qs = (const G f16 *)(qs0 + (unsigned long)e * qsn);
  const u32 r_my = rw + c, rr = r_my < rows ? r_my : rows - 1u;
  const unsigned long bi = tiled ? (unsigned long)(rr >> 4u) * nb * 16u + (rr & 15u) : (unsigned long)rr * nb;
  const G u8 *wrow = qw + bi * 32u;
  const G f16 *srow = qs + bi;

  const u32 pj0 = t0 >> 2u, o0 = t0 & 3u;
  const u32 pid0 = list[pb + (pj0 < npp ? pj0 : 0u)];
  const G u8 *xp0 = X + (unsigned long)(pid0 / xdiv) * xs + o0 * 16u;
  const u32 lq0 = pj0 * P19_128_QS + o0 * 16u;
  const u32 pj1 = 64u + pj0;
  const u32 pid1 = list[pb + (pj1 < npp ? pj1 : 0u)];
  const G u8 *xp1 = X + (unsigned long)(pid1 / xdiv) * xs + o0 * 16u;
  const u32 lq1 = pj1 * P19_128_QS + o0 * 16u;

  const u32 dk = t0 >> 7u, dj = t0 & 127u, dm = dj & 15u;
  const u32 ld = dk * P19_128_TP + (dj & ~15u) + (dm & 1u) * 8u + (dm >> 1u);
  const u32 pid_d = list[pb + (dj < npp ? dj : 0u)];
  const G float *xd = (const G float *)(X + (unsigned long)(pid_d / xdiv) * xs + 32u * nb) + dk;

  u32x4 rq0, rq1;
  float rd;
  v8i x8z = (v8i)(0);
  __asm__ volatile("" : "+v"(x8z));
  f8 a0 = (f8)(0.0f), a1 = (f8)(0.0f), a2 = (f8)(0.0f), a3 = (f8)(0.0f);
  f8 a4 = (f8)(0.0f), a5 = (f8)(0.0f), a6 = (f8)(0.0f), a7 = (f8)(0.0f);

  rq0 = *(const G u32x4 *)xp0;
  if (do_64) rq1 = *(const G u32x4 *)xp1;
  rd = xd[0];
  *(LDSP u32x4 *)(p19_dn128_lds.s.q[0] + lq0) = rq0;
  if (do_64) *(LDSP u32x4 *)(p19_dn128_lds.s.q[0] + lq1) = rq1;
  p19_dn128_lds.s.d[0][ld] = rd;
  lbarrier();

  x8_v4i w0[2], w1[2];
  f16 wd[2];
  w0[0] = __builtin_bit_cast(x8_v4i, ((const G u32x4 *)wrow)[0]);
  w1[0] = __builtin_bit_cast(x8_v4i, ((const G u32x4 *)wrow)[1]);
  wd[0] = srow[0];

  u32 bf = 0u;
  for (u32 kb0 = 0u; kb0 < nb; kb0 += P19_128_KB) {
    const int more = kb0 + P19_128_KB < nb;
    const u32 w_next = more ? (P19_128_KB * wst) : 0u, s_next = more ? (P19_128_KB * sst) : 0u;
    if (more) {
      rq0 = *(const G u32x4 *)(xp0 + ((kb0 + P19_128_KB) << 5u));
      if (do_64) rq1 = *(const G u32x4 *)(xp1 + ((kb0 + P19_128_KB) << 5u));
      rd = xd[kb0 + P19_128_KB];
    }
    if (rw < rows) {
#pragma unroll
      for (u32 k = 0u; k < P19_128_KB; k++) {
        const u32 sc = k & 1u, sn = sc ^ 1u;
        const u32 w_off = (k + 1u < P19_128_KB) ? ((k + 1u) * wst) : w_next;
        const u32 s_off = (k + 1u < P19_128_KB) ? ((k + 1u) * sst) : s_next;
        const G u32x4 *p = (const G u32x4 *)(wrow + w_off);
        w0[sn] = __builtin_bit_cast(x8_v4i, p[0]);
        w1[sn] = __builtin_bit_cast(x8_v4i, p[1]);
        wd[sn] = srow[s_off];
        float wdk0 = (float)wd[sc];
        __asm__ volatile("" : "+v"(wdk0));
        float wdk1 = wdk0;
        __asm__ volatile("" : "+v"(wdk1));
#define P19_DN128_STEP(J_, A_) do { \
          const LDSP u8 *_ap = p19_dn128_lds.s.q[bf] + (16u * (J_) + c) * P19_128_QS + (k << 5u); \
          const x8_v4i _a0 = *(const LDSP x8_v4i *)_ap, _a1 = *(const LDSP x8_v4i *)(_ap + 16u); \
          const LDSP f32x4 *_dp = (const LDSP f32x4 *)(p19_dn128_lds.s.d[bf] + k * P19_128_TP + 16u * (J_) + 8u * h); \
          const f32x4 _d0 = _dp[0], _d1 = _dp[1]; \
          v8i _cc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, _a0, true, w0[sc], x8z, false); \
          _cc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, _a1, true, w1[sc], _cc, false); \
          P19_IU8_ACC(A_, _cc, wdk0, wdk1, _d0, _d1); \
          __asm__ volatile("" : "+v"(A_)); \
        } while (0)
        P19_DN128_STEP(0u, a0); P19_DN128_STEP(1u, a1);
        if (do_32) { P19_DN128_STEP(2u, a2); P19_DN128_STEP(3u, a3); }
        if (do_64) { P19_DN128_STEP(4u, a4); P19_DN128_STEP(5u, a5); }
        if (do_96) { P19_DN128_STEP(6u, a6); P19_DN128_STEP(7u, a7); }
#undef P19_DN128_STEP
      }
      wrow += P19_128_KB * wst; srow += P19_128_KB * sst;
    }
    if (more) {
      *(LDSP u32x4 *)(p19_dn128_lds.s.q[bf ^ 1u] + lq0) = rq0;
      if (do_64) *(LDSP u32x4 *)(p19_dn128_lds.s.q[bf ^ 1u] + lq1) = rq1;
      p19_dn128_lds.s.d[bf ^ 1u][ld] = rd;
    }
    lbarrier();
    bf ^= 1u;
  }

  const u32 c4 = l * 4u, r_out4 = rb + c4;
#define P19_DN128_EP(HP_, A0_, A1_) do { \
    const u32 _h0 = (HP_) * 32u; \
    if (_h0 < npp) { \
      const u32 _nh = npp - _h0 < 32u ? npp - _h0 : 32u; \
      if (HP_) lbarrier(); \
      _Pragma("unroll") for (u32 _v = 0u; _v < 8u; _v++) { \
        const u32 _p0 = 2u * _v + h, _p1 = 16u + _p0; \
        if (_p0 < _nh) p19_dn128_lds.y[_p0][16u * w + c] = (f16)__builtin_fminf(__builtin_fmaxf((A0_)[_v], -65504.0f), 65504.0f); \
        if (_p1 < _nh) p19_dn128_lds.y[_p1][16u * w + c] = (f16)__builtin_fminf(__builtin_fmaxf((A1_)[_v], -65504.0f), 65504.0f); \
      } \
      lbarrier(); \
      if (r_out4 < rows) { \
        for (u32 _pj = w; _pj < _nh; _pj += 8u) { \
          const u32 _pid = list[pb + _h0 + _pj]; \
          G dwf17_h4 *_dst = (G dwf17_h4 *)((G f16 *)(Y + (unsigned long)_pid * ys) + r_out4); \
          const dwf17_h4 _v4 = *(const LDSP dwf17_h4 *)&p19_dn128_lds.y[_pj][c4]; \
          if (nt_y) __builtin_nontemporal_store(_v4, _dst); \
          else *_dst = _v4; \
        } \
      } \
    } \
  } while (0)
  P19_DN128_EP(0u, a0, a1); P19_DN128_EP(1u, a2, a3);
  P19_DN128_EP(2u, a4, a5); P19_DN128_EP(3u, a6, a7);
#undef P19_DN128_EP
}

KERNEL ie_gemm_x8_f16w_wl128_iu8(const G u32 *qw0, const G u16 *qs0, const G u8 *X, G u8 *Y, u32 rows, u32 nb,
                                 const G u32 *list, const G u32 *offs, const G u32 *tiles, const G u32 *ntiles,
                                 u32 qwn, u32 qsn, u32 xs, u32 ys, u32 xdiv, u32 kind) {
  p19_dn128_body(qw0, qs0, X, Y, rows, nb, list, offs, tiles, ntiles, qwn, qsn, xs, ys, xdiv, kind, 0);
}
KERNEL ie_gemm_x8_f16w_wl128_iu8_nt(const G u32 *qw0, const G u16 *qs0, const G u8 *X, G u8 *Y, u32 rows, u32 nb,
                                    const G u32 *list, const G u32 *offs, const G u32 *tiles, const G u32 *ntiles,
                                    u32 qwn, u32 qsn, u32 xs, u32 ys, u32 xdiv, u32 kind) {
  p19_dn128_body(qw0, qs0, X, Y, rows, nb, list, offs, tiles, ntiles, qwn, qsn, xs, ys, xdiv, kind, 1);
}

/* -------------------------------------------------------------------------
 * 19D: ie_gemm_q8w_260x64_iu8
 *   Native iu8 1-WG-all-260-rows x 64 toks: 175v / 28s / 20,480 B / w=8 (2 WGs/CU = 1 wave!).
 *   row_a <-> row_b ping-pong hides 100% L2 latency, 2x fewer W loads, 1x X DRAM read, 0-ULP exact.
 * ------------------------------------------------------------------------- */
static LDS union {
  struct {
    u8 q[2][Q6_TP * Q6_QS];    /* 18,432 B */
    float d[2][Q6_KB * Q6_TP]; /*  2,048 B -> 20,480 B */
  } s;
  float y[16u][264u];          /* 16,896 B */
} p19_260_lds __attribute__((aligned(16)));

KERNEL ie_gemm_q8w_260x64_iu8(const G u32 *qw, const G f16 *qs, const G u8 *xq, G float *y, u32 rows, u32 nb,
                              const G float *bias, const G float *res, u32 T, u32 xs, u32 ys, u32 rs) {
  (void)rows;
  const u32 p0 = wgid() << 6u;
  if (p0 >= T) return;
  const u32 npp = T - p0 < 64u ? T - p0 : 64u;
  const u32 t0 = tid(), w = (u32)p19_rfl(t0 >> 5u), l = lane(), h = l >> 4u, c = l & 15u;
  const u32 r_a = w * 32u + c, r_b = r_a + 16u;
  const unsigned long w_d16 = (unsigned long)nb * 512u, s_d16 = (unsigned long)nb * 16u;
  const G u8 *wrow_a = (const G u8 *)qw + (unsigned long)r_a * nb * 32u;
  const G f16 *srow_a = qs + (unsigned long)r_a * nb;

  const u32 pj0 = t0 >> 3u, o0 = t0 & 7u;
  const G u8 *xp0 = xq + (unsigned long)(p0 + (pj0 < npp ? pj0 : 0u)) * xs + o0 * 16u;
  const u32 lq0 = pj0 * Q6_QS + o0 * 16u;
  const u32 pj1 = 32u + pj0;
  const G u8 *xp1 = xq + (unsigned long)(p0 + (pj1 < npp ? pj1 : 0u)) * xs + o0 * 16u;
  const u32 lq1 = pj1 * Q6_QS + o0 * 16u;

  const u32 dk = t0 >> 6u, dj = t0 & 63u, dm = dj & 15u;
  const u32 ld = dk * Q6_TP + (dj & ~15u) + (dm & 1u) * 8u + (dm >> 1u);
  const G float *xd = (const G float *)(xq + (unsigned long)(p0 + (dj < npp ? dj : 0u)) * xs + 32u * nb) + dk;

  u32x4 rq0, rq1;
  float rd;
  v8i x8z = (v8i)(0);
  __asm__ volatile("" : "+v"(x8z));
  f8 aa0 = (f8)(0.0f), aa1 = (f8)(0.0f), aa2 = (f8)(0.0f), aa3 = (f8)(0.0f);
  f8 ab0 = (f8)(0.0f), ab1 = (f8)(0.0f), ab2 = (f8)(0.0f), ab3 = (f8)(0.0f);
  f8 ae = (f8)(0.0f);

  rq0 = *(const G u32x4 *)xp0; rq1 = *(const G u32x4 *)xp1; rd = xd[0];
  *(LDSP u32x4 *)(p19_260_lds.s.q[0] + lq0) = rq0;
  *(LDSP u32x4 *)(p19_260_lds.s.q[0] + lq1) = rq1;
  p19_260_lds.s.d[0][ld] = rd;
  lbarrier();

  x8_v4i wc0 = __builtin_bit_cast(x8_v4i, ((const G u32x4 *)wrow_a)[0]);
  x8_v4i wc1 = __builtin_bit_cast(x8_v4i, ((const G u32x4 *)wrow_a)[1]);
  f16 sc = srow_a[0];

  u32 bf = 0u;
  for (u32 kb0 = 0u; kb0 < nb; kb0 += Q6_KB) {
    const int more = kb0 + Q6_KB < nb;
    const u32 s_next = more ? Q6_KB : 0u, w_next = more ? (Q6_KB << 5u) : 0u;
    if (more) {
      rq0 = *(const G u32x4 *)(xp0 + ((kb0 + Q6_KB) << 5u));
      rq1 = *(const G u32x4 *)(xp1 + ((kb0 + Q6_KB) << 5u));
      rd = xd[kb0 + Q6_KB];
    }
#pragma clang loop unroll(disable)
    for (u32 k = 0u; k < Q6_KB; k++) {
      const u32 w_off = (k + 1u < Q6_KB) ? ((k + 1u) << 5u) : w_next;
      const u32 s_off = (k + 1u < Q6_KB) ? (k + 1u) : s_next;
      const G u32x4 *pb = (const G u32x4 *)(wrow_a + w_d16 + (k << 5u));
      const x8_v4i wn0 = __builtin_bit_cast(x8_v4i, pb[0]);
      const x8_v4i wn1 = __builtin_bit_cast(x8_v4i, pb[1]);
      const f16 sn = srow_a[s_d16 + k];
      {
        float wk0 = (float)sc;
        __asm__ volatile("" : "+v"(wk0));
        float wk1 = wk0;
        __asm__ volatile("" : "+v"(wk1));
#define P19_260_J(J_, A_, W0_, W1_) do { \
          const LDSP u8 *_ap = p19_260_lds.s.q[bf] + (16u * (J_) + c) * Q6_QS + (k << 5u); \
          const x8_v4i _a0 = *(const LDSP x8_v4i *)_ap, _a1 = *(const LDSP x8_v4i *)(_ap + 16u); \
          const LDSP f32x4 *_dp = (const LDSP f32x4 *)(p19_260_lds.s.d[bf] + k * Q6_TP + 16u * (J_) + 8u * h); \
          const f32x4 _d0 = _dp[0], _d1 = _dp[1]; \
          v8i _cc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, _a0, true, (W0_), x8z, false); \
          _cc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, _a1, true, (W1_), _cc, false); \
          P19_IU8_ACC(A_, _cc, wk0, wk1, _d0, _d1); \
          __asm__ volatile("" : "+v"(A_)); \
        } while (0)
        P19_260_J(0u, aa0, wc0, wc1); P19_260_J(1u, aa1, wc0, wc1);
        P19_260_J(2u, aa2, wc0, wc1); P19_260_J(3u, aa3, wc0, wc1);
      }
      const G u32x4 *pa = (const G u32x4 *)(wrow_a + w_off);
      wc0 = __builtin_bit_cast(x8_v4i, pa[0]);
      wc1 = __builtin_bit_cast(x8_v4i, pa[1]);
      sc = srow_a[s_off];
      {
        float wk0 = (float)sn;
        __asm__ volatile("" : "+v"(wk0));
        float wk1 = wk0;
        __asm__ volatile("" : "+v"(wk1));
        P19_260_J(0u, ab0, wn0, wn1); P19_260_J(1u, ab1, wn0, wn1);
        P19_260_J(2u, ab2, wn0, wn1); P19_260_J(3u, ab3, wn0, wn1);
#undef P19_260_J
      }
    }
    if (w < 4u) {
      const unsigned long bi_e = (unsigned long)(256u + (c & 3u)) * nb + kb0;
      const G u8 *wrow_e = (const G u8 *)qw + bi_e * 32u;
      const G f16 *srow_e = qs + bi_e;
#pragma clang loop unroll(disable)
      for (u32 k = 0u; k < Q6_KB; k++) {
        const G u32x4 *pe = (const G u32x4 *)(wrow_e + (k << 5u));
        const x8_v4i we0 = __builtin_bit_cast(x8_v4i, pe[0]);
        const x8_v4i we1 = __builtin_bit_cast(x8_v4i, pe[1]);
        float wke0 = (float)srow_e[k];
        __asm__ volatile("" : "+v"(wke0));
        float wke1 = wke0;
        __asm__ volatile("" : "+v"(wke1));
        const LDSP u8 *ap = p19_260_lds.s.q[bf] + (16u * w + c) * Q6_QS + (k << 5u);
        const x8_v4i a0 = *(const LDSP x8_v4i *)ap, a1 = *(const LDSP x8_v4i *)(ap + 16u);
        const LDSP f32x4 *dp = (const LDSP f32x4 *)(p19_260_lds.s.d[bf] + k * Q6_TP + 16u * w + 8u * h);
        const f32x4 d0 = dp[0], d1 = dp[1];
        v8i ce = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0, true, we0, x8z, false);
        ce = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1, true, we1, ce, false);
        P19_IU8_ACC(ae, ce, wke0, wke1, d0, d1);
        __asm__ volatile("" : "+v"(ae));
      }
    }
    wrow_a += Q6_KB * 32u;
    srow_a += Q6_KB;
    if (more) {
      *(LDSP u32x4 *)(p19_260_lds.s.q[bf ^ 1u] + lq0) = rq0;
      *(LDSP u32x4 *)(p19_260_lds.s.q[bf ^ 1u] + lq1) = rq1;
      p19_260_lds.s.d[bf ^ 1u][ld] = rd;
    }
    lbarrier();
    bf ^= 1u;
  }

  const float bva = bias ? bias[r_a] : 0.0f;
  const float bvb = bias ? bias[r_b] : 0.0f;
  const float bve = (bias && w < 4u && c < 4u) ? bias[256u + c] : 0.0f;
#define P19_260_EP(J_, AA_, AB_) do { \
    const u32 _j0 = (J_) * 16u; \
    if (_j0 < npp) { \
      const u32 _nj = (npp - _j0 < 16u) ? (npp - _j0) : 16u; \
      if (J_) lbarrier(); \
      _Pragma("unroll") for (u32 _v = 0u; _v < 8u; _v++) { \
        const u32 _pj = 2u * _v + h; \
        if (_pj < _nj) { \
          p19_260_lds.y[_pj][r_a] = (AA_)[_v] + bva; \
          p19_260_lds.y[_pj][r_b] = (AB_)[_v] + bvb; \
          if (w == (J_) && c < 4u) p19_260_lds.y[_pj][256u + c] = ae[_v] + bve; \
        } \
      } \
      lbarrier(); \
      for (u32 _pj = w; _pj < _nj; _pj += 8u) { \
        const u32 _pid = p0 + _j0 + _pj; \
        G float *_dst = y + (unsigned long)_pid * ys; \
        const G float *_rp = res ? res + (unsigned long)_pid * rs : 0; \
        _Pragma("clang loop unroll(disable)") for (u32 _ci = 0u; _ci < 8u; _ci++) { \
          const u32 _col = _ci * 32u + l; \
          float _val = p19_260_lds.y[_pj][_col]; \
          if (_rp) _val += _rp[_col]; \
          _dst[_col] = _val; \
        } \
        if (l < 4u) { \
          const u32 _col = 256u + l; \
          float _val = p19_260_lds.y[_pj][_col]; \
          if (_rp) _val += _rp[_col]; \
          _dst[_col] = _val; \
        } \
      } \
    } \
  } while (0)
  P19_260_EP(0u, aa0, ab0); P19_260_EP(1u, aa1, ab1);
  P19_260_EP(2u, aa2, ab2); P19_260_EP(3u, aa3, ab3);
#undef P19_260_EP
}

#endif

#if defined(__GFX11__) && !defined(X8_SFX)
/* === PATCH 21A-1: ie_gemm_q8w_p21_32x64 (T=17..64, double-buffered 27,648 B LDS -> 2 WGs/CU,
 * 1 barrier/step, 100% coalesced 128B W+X, prio=0, 2 row-tiles x 4 K-slices) === */
static LDS union {
  struct {
    u32x4 wq[2u][32u][8u];  /*  8,192 B: W[bf][r][c ^ (r & 7)] */
    u32x4 xq[2u][64u][8u];  /* 16,384 B: X[bf][t][c ^ (t & 7)] */
    float ws[2u][4u][32u];  /*  1,024 B: W scales */
    float xd[2u][4u][64u];  /*  2,048 B: X scales */
  } s;                      /* 27,648 B <= 32,768 B -> FULL 2 WGs/CU */
  struct {
    float red[2u][3u][2u][8u][32u]; /* 12,288 B */
    float y[32u][32u];              /*  4,096 B -> 16,384 B */
  } ep;
} p21_32x64_lds __attribute__((aligned(16)));

KERNEL ie_gemm_q8w_p21_32x64(const G u32 *qw, const G f16 *qs, const G u8 *xq, G float *y, u32 rows, u32 nb,
                             const G float *bias, const G float *res, u32 T, u32 xs, u32 ys, u32 rs) {
  const u32 p0 = wgid() * 64u, rb = tokid() * 32u;
  if (p0 >= T || rb >= rows) return;
  const u32 npp = T - p0 < 64u ? T - p0 : 64u;
  const u32 t0 = tid(), w = t0 >> 5u, l = lane(), h = l >> 4u, c = l & 15u;

  /* Coalesced 128 B full-line W (32 rows x 128 B = 4096 B -> 1 u32x4/thread) */
  const u32 wr_base = t0 >> 3u, wc = t0 & 7u;
  const unsigned long nb32 = (unsigned long)nb * 32u;
  const u32 r_g = rb + wr_base;
  const G u8 *wp = (const G u8 *)qw + (unsigned long)(r_g < rows ? r_g : rows - 1u) * nb32 + wc * 16u;
  const u32 has_ws = t0 < 32u;
  const u32 ws_rg = rb + (t0 & 31u);
  const G f16 *wsp = qs + (unsigned long)(ws_rg < rows ? ws_rg : rows - 1u) * nb;

  /* Coalesced 128 B full-line X (64 toks x 128 B -> 2 u32x4/thread) */
  const u32 pj0 = wr_base, pj1 = wr_base + 32u;
  const int v_x0 = (pj0 < npp), v_x1 = (pj1 < npp);
  const G u8 *xp0 = xq + (unsigned long)(p0 + (v_x0 ? pj0 : 0u)) * xs + wc * 16u;
  const G u8 *xp1 = xq + (unsigned long)(p0 + (v_x1 ? pj1 : 0u)) * xs + wc * 16u;
  const u32 dk = t0 >> 6u, dj = t0 & 63u, dm = dj & 15u;
  const int v_xd = (dj < npp);
  const u32 ld = (dj & ~15u) + (dm & 1u) * 8u + (dm >> 1u);
  const G float *xdp = (const G float *)(xq + (unsigned long)(p0 + (v_xd ? dj : 0u)) * xs + 32u * nb) + dk;
  const u32 swz = wc ^ (wr_base & 7u);

  u32x4 rw, rx0, rx1;
  q6_h4 rws = (q6_h4){(f16)0.0f, (f16)0.0f, (f16)0.0f, (f16)0.0f};
  float rxd;
#define P21S_FETCH(kb0_)                                                        \
  do {                                                                          \
    const u32 _bo = (kb0_) << 5u;                                               \
    rw = *(const G u32x4 *)(wp + _bo);                                          \
    rx0 = v_x0 ? *(const G u32x4 *)(xp0 + _bo) : (u32x4)(0u);                   \
    rx1 = v_x1 ? *(const G u32x4 *)(xp1 + _bo) : (u32x4)(0u);                   \
    if (has_ws) rws = *(const G q6_h4 *)(wsp + (kb0_));                         \
    rxd = v_xd ? xdp[(kb0_)] : 0.0f;                                            \
  } while (0)
#define P21S_STORE(bf_)                                                         \
  do {                                                                          \
    p21_32x64_lds.s.wq[bf_][wr_base][swz] = rw;                                 \
    p21_32x64_lds.s.xq[bf_][wr_base][swz] = rx0;                                \
    p21_32x64_lds.s.xq[bf_][wr_base + 32u][swz] = rx1;                          \
    if (has_ws) {                                                               \
      p21_32x64_lds.s.ws[bf_][0][t0] = (float)rws[0];                           \
      p21_32x64_lds.s.ws[bf_][1][t0] = (float)rws[1];                           \
      p21_32x64_lds.s.ws[bf_][2][t0] = (float)rws[2];                           \
      p21_32x64_lds.s.ws[bf_][3][t0] = (float)rws[3];                           \
    }                                                                           \
    p21_32x64_lds.s.xd[bf_][dk][ld] = rxd;                                      \
  } while (0)

  v8i x8z = (v8i)(0);
  __asm__ volatile("" : "+v"(x8z));
  float acc[4][8];
#pragma unroll
  for (u32 j = 0u; j < 4u; j++)
#pragma unroll
    for (u32 v = 0u; v < 8u; v++) acc[j][v] = 0.0f;

  P21S_FETCH(0u);
  P21S_STORE(0u);
  lbarrier();

  const u32 rw_idx = w >> 2u, kw = w & 3u;
  const u32 rm = rw_idx * 16u + c;
  const u32 c7 = c & 7u;
  const u32 k0 = (kw << 1u) ^ c7;
  const u32 k1 = ((kw << 1u) | 1u) ^ c7;

  u32 bf = 0u;
  for (u32 kb0 = 0u; kb0 < nb; kb0 += 4u) {
    const int more = (kb0 + 4u < nb);
    if (more) P21S_FETCH(kb0 + 4u);

    const float wsc = p21_32x64_lds.s.ws[bf][kw][rm];
    const x8_v4i w0 = __builtin_bit_cast(x8_v4i, p21_32x64_lds.s.wq[bf][rm][k0]);
    const x8_v4i w1 = __builtin_bit_cast(x8_v4i, p21_32x64_lds.s.wq[bf][rm][k1]);
#pragma unroll
    for (u32 j = 0u; j < 4u; j++) {
      const u32 tb = j * 16u;
      if (tb >= npp) break;
      const x8_v4i a0 = __builtin_bit_cast(x8_v4i, p21_32x64_lds.s.xq[bf][tb + c][k0]);
      const x8_v4i a1 = __builtin_bit_cast(x8_v4i, p21_32x64_lds.s.xq[bf][tb + c][k1]);
      v8i cc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0, true, w0, x8z, false);
      cc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1, true, w1, cc, false);
      const LDSP f32x4 *dp = (const LDSP f32x4 *)(&p21_32x64_lds.s.xd[bf][kw][tb + 8u * h]);
      const f32x4 d0 = dp[0], d1 = dp[1];
      acc[j][0] += (wsc * d0.x) * (float)cc[0]; acc[j][1] += (wsc * d0.y) * (float)cc[1];
      acc[j][2] += (wsc * d0.z) * (float)cc[2]; acc[j][3] += (wsc * d0.w) * (float)cc[3];
      acc[j][4] += (wsc * d1.x) * (float)cc[4]; acc[j][5] += (wsc * d1.y) * (float)cc[5];
      acc[j][6] += (wsc * d1.z) * (float)cc[6]; acc[j][7] += (wsc * d1.w) * (float)cc[7];
    }

    if (more) {
      P21S_STORE(bf ^ 1u);
      lbarrier();
      bf ^= 1u;
    }
  }
#undef P21S_FETCH
#undef P21S_STORE

  const u32 r_my = rb + rm;
  const float bv = (bias && r_my < rows) ? bias[r_my] : 0.0f;
  const u32 r_out = rb + l;
#pragma unroll
  for (u32 hp = 0u; hp < 2u; hp++) {
    const u32 h0 = hp * 32u;
    if (h0 >= npp) break;
    const u32 nh = (npp - h0 < 32u) ? (npp - h0) : 32u;
    lbarrier();
    if (kw > 0u) {
#pragma unroll
      for (u32 j = 0u; j < 2u; j++)
#pragma unroll
        for (u32 v = 0u; v < 8u; v++) p21_32x64_lds.ep.red[rw_idx][kw - 1u][j][v][l] = acc[2u * hp + j][v];
    }
    lbarrier();
    if (kw == 0u) {
#pragma unroll
      for (u32 j = 0u; j < 2u; j++)
#pragma unroll
        for (u32 v = 0u; v < 8u; v++) {
          const u32 pj = 16u * j + 2u * v + h;
          if (pj < nh) {
            p21_32x64_lds.ep.y[pj][rm] = acc[2u * hp + j][v] + p21_32x64_lds.ep.red[rw_idx][0][j][v][l]
                                       + p21_32x64_lds.ep.red[rw_idx][1][j][v][l] + p21_32x64_lds.ep.red[rw_idx][2][j][v][l] + bv;
          }
        }
    }
    lbarrier();
    if (r_out < rows) {
      for (u32 pj = w; pj < nh; pj += 8u) {
        const u32 pid = p0 + h0 + pj;
        float val = p21_32x64_lds.ep.y[pj][l];
        if (res) val += res[(unsigned long)pid * rs + r_out];
        y[(unsigned long)pid * ys + r_out] = val;
      }
    }
  }
}

/* === PATCH 21A-2: ie_gemm_q8w_p21_32x128 (T=65..128 single weight pass!, 23,040 B LDS -> 2 WGs/CU,
 * 134v / w=10, 100% coalesced 128B W+X, ZERO K-split, ZERO s_setprio, 64+ WGs on rows=2048!) === */
static LDS union {
  struct {
    u32x4 wq[32u][8u];   /*  4,096 B: W[r][c ^ (r & 7)] */
    u32x4 xq[128u][8u];  /* 16,384 B: X[t][c ^ (t & 7)] */
    float ws[4u][32u];   /*    512 B: W scales */
    float xd[4u][128u];  /*  2,048 B: X scales */
  } s;                   /* 23,040 B <= 32,768 B -> FULL 2 WGs/CU */
  float y[64u][32u];     /*  8,192 B: coalesced Y epilogue [64 toks x 32 rows] */
} p21_32x128_lds __attribute__((aligned(16)));

KERNEL ie_gemm_q8w_p21_32x128(const G u32 *qw, const G f16 *qs, const G u8 *xq, G float *y, u32 rows, u32 nb,
                              const G float *bias, const G float *res, u32 T, u32 xs, u32 ys, u32 rs) {
  const u32 p0 = wgid() * 128u, rb = tokid() * 32u;
  if (p0 >= T || rb >= rows) return;
  const u32 npp = T - p0 < 128u ? T - p0 : 128u;
  const u32 t0 = tid(), w = t0 >> 5u, l = lane(), h = l >> 4u, c = l & 15u;

  /* Coalesced 128 B W (32 rows x 128 B -> 1 u32x4/thread) */
  const u32 r_base = t0 >> 3u, wc = t0 & 7u;
  const unsigned long nb32 = (unsigned long)nb * 32u;
  const u32 rg0 = rb + r_base;
  const G u8 *wp = (const G u8 *)qw + (unsigned long)(rg0 < rows ? rg0 : rows - 1u) * nb32 + wc * 16u;
  const u32 has_ws = t0 < 32u;
  const u32 ws_rg = rb + (t0 & 31u);
  const G f16 *wsp = qs + (unsigned long)(ws_rg < rows ? ws_rg : rows - 1u) * nb;

  /* Coalesced 128 B X (128 toks x 128 B -> 4 u32x4/thread) */
  const G u8 *xp[4];
#pragma unroll
  for (u32 s = 0u; s < 4u; s++) {
    const u32 pj = r_base + 32u * s;
    xp[s] = xq + (unsigned long)(p0 + (pj < npp ? pj : 0u)) * xs + wc * 16u;
  }
  const u32 dk0 = t0 >> 7u, dj = t0 & 127u, dm = dj & 15u;
  const u32 ld = (dj & ~15u) + (dm & 1u) * 8u + (dm >> 1u);
  const G float *xdp = (const G float *)(xq + (unsigned long)(p0 + (dj < npp ? dj : 0u)) * xs + 32u * nb) + dk0;
  const u32 swz = wc ^ (r_base & 7u);

  u32x4 rw, rx[4];
  q6_h4 rws = (q6_h4){(f16)0.0f, (f16)0.0f, (f16)0.0f, (f16)0.0f};
  float rxd0, rxd1;
#define P21M_FETCH(kb0_)                                                                  \
  do {                                                                                    \
    const u32 _bo = (kb0_) << 5u;                                                         \
    rw = *(const G u32x4 *)(wp + _bo);                                                    \
    _Pragma("unroll") for (u32 s = 0u; s < 4u; s++) rx[s] = *(const G u32x4 *)(xp[s] + _bo); \
    if (has_ws) rws = *(const G q6_h4 *)(wsp + (kb0_));                                   \
    rxd0 = xdp[(kb0_)];                                                                   \
    rxd1 = xdp[(kb0_) + 2u];                                                              \
  } while (0)
#define P21M_STORE()                                                                      \
  do {                                                                                    \
    p21_32x128_lds.s.wq[r_base][swz] = rw;                                                \
    _Pragma("unroll") for (u32 s = 0u; s < 4u; s++) p21_32x128_lds.s.xq[r_base + 32u * s][swz] = rx[s]; \
    if (has_ws) {                                                                         \
      p21_32x128_lds.s.ws[0][t0] = (float)rws[0];                                         \
      p21_32x128_lds.s.ws[1][t0] = (float)rws[1];                                         \
      p21_32x128_lds.s.ws[2][t0] = (float)rws[2];                                         \
      p21_32x128_lds.s.ws[3][t0] = (float)rws[3];                                         \
    }                                                                                     \
    p21_32x128_lds.s.xd[dk0][ld] = rxd0;                                                  \
    p21_32x128_lds.s.xd[dk0 + 2u][ld] = rxd1;                                             \
  } while (0)

  v8i x8z = (v8i)(0);
  __asm__ volatile("" : "+v"(x8z));
  float acc[2][8];
#pragma unroll
  for (u32 n = 0u; n < 2u; n++)
#pragma unroll
    for (u32 v = 0u; v < 8u; v++) acc[n][v] = 0.0f;

  P21M_FETCH(0u);
  P21M_STORE();
  lbarrier();

  /* 2 row-tiles (16r each) x 4 token-tiles (32t each) -> ZERO K-split reduction! */
  const u32 wm = w >> 2u, wn = w & 3u;
  const u32 rm = wm * 16u + c;
  const u32 tn0 = wn * 32u + c, tn1 = tn0 + 16u;
  const u32 c7 = c & 7u;

  for (u32 kb0 = 0u; kb0 < nb; kb0 += 4u) {
    const int more = (kb0 + 4u < nb);
    if (more) P21M_FETCH(kb0 + 4u);

    if (wn * 32u < npp) {
#pragma clang loop unroll(disable)
      for (u32 k = 0u; k < 4u; k++) {
        const u32 k0 = (k << 1u) ^ c7;
        const u32 k1 = ((k << 1u) | 1u) ^ c7;
        const x8_v4i w0 = __builtin_bit_cast(x8_v4i, p21_32x128_lds.s.wq[rm][k0]);
        const x8_v4i w1 = __builtin_bit_cast(x8_v4i, p21_32x128_lds.s.wq[rm][k1]);
        const float wsc = p21_32x128_lds.s.ws[k][rm];
        const x8_v4i a0_0 = __builtin_bit_cast(x8_v4i, p21_32x128_lds.s.xq[tn0][k0]);
        const x8_v4i a1_0 = __builtin_bit_cast(x8_v4i, p21_32x128_lds.s.xq[tn0][k1]);
        const x8_v4i a0_1 = __builtin_bit_cast(x8_v4i, p21_32x128_lds.s.xq[tn1][k0]);
        const x8_v4i a1_1 = __builtin_bit_cast(x8_v4i, p21_32x128_lds.s.xq[tn1][k1]);
        v8i c0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0_0, true, w0, x8z, false);
        v8i c1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0_1, true, w0, x8z, false);
        c0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1_0, true, w1, c0, false);
        c1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1_1, true, w1, c1, false);
        const LDSP f32x4 *dp0 = (const LDSP f32x4 *)(&p21_32x128_lds.s.xd[k][wn * 32u + 8u * h]);
        const f32x4 d00 = dp0[0], d01 = dp0[1];
        acc[0][0] += (wsc * d00.x) * (float)c0[0]; acc[0][1] += (wsc * d00.y) * (float)c0[1];
        acc[0][2] += (wsc * d00.z) * (float)c0[2]; acc[0][3] += (wsc * d00.w) * (float)c0[3];
        acc[0][4] += (wsc * d01.x) * (float)c0[4]; acc[0][5] += (wsc * d01.y) * (float)c0[5];
        acc[0][6] += (wsc * d01.z) * (float)c0[6]; acc[0][7] += (wsc * d01.w) * (float)c0[7];
        const LDSP f32x4 *dp1 = (const LDSP f32x4 *)(&p21_32x128_lds.s.xd[k][wn * 32u + 16u + 8u * h]);
        const f32x4 d10 = dp1[0], d11 = dp1[1];
        acc[1][0] += (wsc * d10.x) * (float)c1[0]; acc[1][1] += (wsc * d10.y) * (float)c1[1];
        acc[1][2] += (wsc * d10.z) * (float)c1[2]; acc[1][3] += (wsc * d10.w) * (float)c1[3];
        acc[1][4] += (wsc * d11.x) * (float)c1[4]; acc[1][5] += (wsc * d11.y) * (float)c1[5];
        acc[1][6] += (wsc * d11.z) * (float)c1[6]; acc[1][7] += (wsc * d11.w) * (float)c1[7];
      }
    }

    if (more) {
      lbarrier();
      P21M_STORE();
      lbarrier();
    }
  }
#undef P21M_FETCH
#undef P21M_STORE

  const u32 r_my = rb + rm;
  const float bv = (bias && r_my < rows) ? bias[r_my] : 0.0f;
  const u32 r_out = rb + l;
#pragma unroll
  for (u32 hp = 0u; hp < 2u; hp++) {
    const u32 h0 = hp * 64u;
    if (h0 >= npp) break;
    const u32 nh = (npp - h0 < 64u) ? (npp - h0) : 64u;
    lbarrier();
    if ((wn >> 1u) == hp) {
      const u32 tbase = (wn & 1u) * 32u;
#pragma unroll
      for (u32 n = 0u; n < 2u; n++)
#pragma unroll
        for (u32 v = 0u; v < 8u; v++) {
          const u32 pj = tbase + 16u * n + 2u * v + h;
          if (pj < nh) p21_32x128_lds.y[pj][rm] = acc[n][v] + bv;
        }
    }
    lbarrier();
    if (r_out < rows) {
      for (u32 pj = w; pj < nh; pj += 8u) {
        const u32 pid = p0 + h0 + pj;
        float val = p21_32x128_lds.y[pj][l];
        if (res) val += res[(unsigned long)pid * rs + r_out];
        y[(unsigned long)pid * ys + r_out] = val;
      }
    }
  }
}
#endif
/* === PATCH 22: 128x128 Zero-Bank-Conflict FP16-WMMA Dense Q8 + MoE wl128 === */
#if defined(__GFX11__) && !defined(X8_SFX)
#define P22_RFL(x) __builtin_amdgcn_readfirstlane((int)(x))
#define P22_SB() __builtin_amdgcn_sched_barrier(0)
typedef f16 p22_h8 __attribute__((ext_vector_type(8)));
static inline __attribute__((always_inline)) p22_h8 p22_lo8(qf_h16 v) {
  return __builtin_shufflevector(v, v, 0, 1, 2, 3, 4, 5, 6, 7);
}
static inline __attribute__((always_inline)) p22_h8 p22_hi8(qf_h16 v) {
  return __builtin_shufflevector(v, v, 8, 9, 10, 11, 12, 13, 14, 15);
}
static inline __attribute__((always_inline)) qf_h16 p22_cat16(p22_h8 a, p22_h8 b) {
  return __builtin_shufflevector(a, b, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
}

/* 22A-1: ie_gemm_q8w_128x128_f16m3[_nt] (128x128, KB=2, 32,768 B -> 2 WGs/CU,
 * 16B-swizzled 0-bank-conflict LDS, saddr 1-VGPR offsets, lgkmcnt(4) pipeline, prio=0) */
static LDS union {
  p22_h8 x[2u][128u][8u]; /* 32,768 B: [bf][t][chunk8 ^ (t & 7)] -> 0 LDS bank conflicts */
  float y[32u][128u];     /* 16,384 B */
} p22_f16m3_lds __attribute__((aligned(16)));

static inline __attribute__((always_inline)) void p22_q8w_128x128_f16m3_body(
    const G u32 *qw, const G f16 *qs, const G u8 *xq, G float *y, u32 rows, u32 nb,
    const G float *bias, const G float *res, u32 T, u32 xs, u32 ys, u32 rs, const int nt_y) {
  const u32 n_tx = (T + 127u) >> 7u, n_ry = (rows + 127u) >> 7u;
  u32 tx = (u32)P22_RFL(wgid()), ry = (u32)P22_RFL(tokid());
  if (n_ry > 1u && n_tx >= 4u) {
    const u32 lin = ry * n_tx + tx;
    const u32 g_band = (nb <= 64u) ? 8u : 4u;
    const u32 blk = g_band * n_tx, b_id = lin / blk, rem = lin - b_id * blk;
    const u32 ry0 = b_id * g_band, g_sz = n_ry - ry0 < g_band ? n_ry - ry0 : g_band;
    ry = ry0 + (rem % g_sz); tx = rem / g_sz;
  }
  const u32 p0 = tx << 7u, rb = ry << 7u;
  if (p0 >= T || rb >= rows) return;
  const u32 npp = T - p0 < 128u ? T - p0 : 128u;
  const u32 t0 = tid(), w = (u32)P22_RFL(t0 >> 5u), l = lane(), c = l & 15u;
  const u32 rw = rb + w * 16u;
  const int row_ok = P22_RFL(rw < rows);
  const u32 r_my = rw + c, rr = r_my < rows ? r_my : rows - 1u;

  const G u8 *qw_b = (const G u8 *)qw;
  const G u8 *qs_b = (const G u8 *)qs;
  u32 w_off = rr * nb * 32u, s_off = rr * nb * 2u;
  const u32 pj = t0 >> 1u, hf = t0 & 1u, pj7 = pj & 7u;
  const G u8 *x_b = xq + (unsigned long)p0 * xs;
  const G u8 *xd_b = x_b + 32u * nb;
  u32 xd_off = (pj < npp ? pj : 0u) * xs;
  u32 xq_off = xd_off + hf * 16u;

  u32x4 rq0 = *(const G u32x4 *)(x_b + xq_off), rq1 = *(const G u32x4 *)(x_b + xq_off + 32u);
  float rd0 = *(const G float *)(xd_b + xd_off), rd1 = *(const G float *)(xd_b + xd_off + 4u);
  {
    const qf_h16 h0 = qf_i8x16_to_h16(rq0, qf_scale128(rd0));
    const qf_h16 h1 = qf_i8x16_to_h16(rq1, qf_scale128(rd1));
    p22_f16m3_lds.x[0][pj][(hf * 2u + 0u) ^ pj7] = p22_lo8(h0);
    p22_f16m3_lds.x[0][pj][(hf * 2u + 1u) ^ pj7] = p22_hi8(h0);
    p22_f16m3_lds.x[0][pj][(4u + hf * 2u + 0u) ^ pj7] = p22_lo8(h1);
    p22_f16m3_lds.x[0][pj][(4u + hf * 2u + 1u) ^ pj7] = p22_hi8(h1);
  }
  lbarrier();

  f8 acc0 = (f8)(0.0f), acc1 = (f8)(0.0f), acc2 = (f8)(0.0f), acc3 = (f8)(0.0f);
  f8 acc4 = (f8)(0.0f), acc5 = (f8)(0.0f), acc6 = (f8)(0.0f), acc7 = (f8)(0.0f);

  u32x4 wq0, wq1, wq2, wq3;
  f16 ws0, ws1;
  {
    const G u32x4 *p0w = (const G u32x4 *)(qw_b + w_off);
    wq0 = p0w[0]; wq1 = p0w[1]; wq2 = p0w[2]; wq3 = p0w[3];
    ws0 = *(const G f16 *)(qs_b + s_off); ws1 = *(const G f16 *)(qs_b + s_off + 2u);
  }

  u32 bf = 0u;
  for (u32 kb0 = 0u; kb0 < nb; kb0 += 2u) {
    const int more = (kb0 + 2u < nb);
    if (more) {
      xq_off += 64u; xd_off += 8u;
      rq0 = *(const G u32x4 *)(x_b + xq_off);
      rq1 = *(const G u32x4 *)(x_b + xq_off + 32u);
      rd0 = *(const G float *)(xd_b + xd_off);
      rd1 = *(const G float *)(xd_b + xd_off + 4u);
    }
    if (row_ok) {
      const f16 wdk0 = ws0 * (f16)128.0f, wdk1 = ws1 * (f16)128.0f;
      if (more) { w_off += 64u; s_off += 4u; }
      ws0 = *(const G f16 *)(qs_b + s_off); ws1 = *(const G f16 *)(qs_b + s_off + 2u);
      const G u32x4 *pn = (const G u32x4 *)(qw_b + w_off);
      u32 ck = lane() & 15u; __asm__ volatile("" : "+v"(ck));
      const u32 c7 = ck & 7u;
#define P22F_LD(OFF_) p22_cat16(_xlo[(OFF_)], _xhi[(OFF_)])
#define P22F_HALF(WQ_, WDK_, KH_, IDX_) do { \
        const qf_h16 _bw = qf_i8x16_to_h16((WQ_), (WDK_)); \
        (WQ_) = pn[IDX_]; \
        const LDSP p22_h8 *_xlo = &p22_f16m3_lds.x[bf][ck][((KH_) * 2u + 0u) ^ c7]; \
        const LDSP p22_h8 *_xhi = &p22_f16m3_lds.x[bf][ck][((KH_) * 2u + 1u) ^ c7]; \
        qf_h16 _a0 = P22F_LD(0u), _a1 = P22F_LD(128u); P22_SB(); \
        acc0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(_a0, _bw, acc0); _a0 = P22F_LD(256u); P22_SB(); \
        acc1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(_a1, _bw, acc1); _a1 = P22F_LD(384u); P22_SB(); \
        acc2 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(_a0, _bw, acc2); _a0 = P22F_LD(512u); P22_SB(); \
        acc3 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(_a1, _bw, acc3); _a1 = P22F_LD(640u); P22_SB(); \
        acc4 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(_a0, _bw, acc4); _a0 = P22F_LD(768u); P22_SB(); \
        acc5 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(_a1, _bw, acc5); _a1 = P22F_LD(896u); P22_SB(); \
        acc6 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(_a0, _bw, acc6); P22_SB(); \
        acc7 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(_a1, _bw, acc7); P22_SB(); \
      } while (0)
      P22F_HALF(wq0, wdk0, 0u, 0);
      P22F_HALF(wq1, wdk0, 1u, 1);
      P22F_HALF(wq2, wdk1, 2u, 2);
      P22F_HALF(wq3, wdk1, 3u, 3);
#undef P22F_HALF
#undef P22F_LD
    }
    if (more) {
      const qf_h16 h0 = qf_i8x16_to_h16(rq0, qf_scale128(rd0));
      const qf_h16 h1 = qf_i8x16_to_h16(rq1, qf_scale128(rd1));
      p22_f16m3_lds.x[bf ^ 1u][pj][(hf * 2u + 0u) ^ pj7] = p22_lo8(h0);
      p22_f16m3_lds.x[bf ^ 1u][pj][(hf * 2u + 1u) ^ pj7] = p22_hi8(h0);
      p22_f16m3_lds.x[bf ^ 1u][pj][(4u + hf * 2u + 0u) ^ pj7] = p22_lo8(h1);
      p22_f16m3_lds.x[bf ^ 1u][pj][(4u + hf * 2u + 1u) ^ pj7] = p22_hi8(h1);
      lbarrier();
      bf ^= 1u;
    }
  }
  const u32 l_ep = lane(), h_ep = l_ep >> 4u, c_ep = l_ep & 15u;
  const float bv = (bias && rw + c_ep < rows) ? bias[rw + c_ep] : 0.0f;
  const u32 col_w = (w & 3u) * 32u + l_ep, r_out = rb + col_w, half_w = w >> 2u;
#define P22F_EP(HP_, A0_, A1_) do { \
    const u32 _h0 = (HP_) * 32u; \
    if (_h0 < npp) { \
      const u32 _nh = npp - _h0 < 32u ? npp - _h0 : 32u; \
      lbarrier(); \
      _Pragma("unroll") for (u32 _v = 0u; _v < 8u; _v++) { \
        const u32 _p0 = 2u * _v + h_ep, _p1 = 16u + _p0; \
        if (_p0 < _nh) p22_f16m3_lds.y[_p0][16u * w + c_ep] = (A0_)[_v] + bv; \
        if (_p1 < _nh) p22_f16m3_lds.y[_p1][16u * w + c_ep] = (A1_)[_v] + bv; \
      } \
      lbarrier(); \
      if (r_out < rows) { \
        for (u32 _pj = half_w; _pj < _nh; _pj += 2u) { \
          const u32 _pid = p0 + _h0 + _pj; \
          float _val = p22_f16m3_lds.y[_pj][col_w]; \
          if (!nt_y && res) _val += res[(unsigned long)_pid * rs + r_out]; \
          G float *_dst = y + (unsigned long)_pid * ys + r_out; \
          if (nt_y) __builtin_nontemporal_store(_val, _dst); \
          else *_dst = _val; \
        } \
      } \
    } \
  } while (0)
  P22F_EP(0u, acc0, acc1); P22F_EP(1u, acc2, acc3); P22F_EP(2u, acc4, acc5); P22F_EP(3u, acc6, acc7);
#undef P22F_EP
}
KERNEL ie_gemm_q8w_128x128_f16m3(const G u32 *qw, const G f16 *qs, const G u8 *xq, G float *y, u32 rows, u32 nb,
                                 const G float *bias, const G float *res, u32 T, u32 xs, u32 ys, u32 rs) {
  p22_q8w_128x128_f16m3_body(qw, qs, xq, y, rows, nb, bias, res, T, xs, ys, rs, 0);
}
KERNEL ie_gemm_q8w_128x128_f16m3_nt(const G u32 *qw, const G f16 *qs, const G u8 *xq, G float *y, u32 rows, u32 nb,
                                    const G float *bias, const G float *res, u32 T, u32 xs, u32 ys, u32 rs) {
  p22_q8w_128x128_f16m3_body(qw, qs, xq, y, rows, nb, bias, res, T, xs, ys, rs, 1);
}

/* 22A-2: ie_gemm_q8w_128x128_f16m3_w3[_nt] (KB=1, 20,480 B 80B-padded 0-bank-conflict LDS,
 * 113v / w=12 = FULL 3 WGs/CU = 24 waves/CU, lgkmcnt(2) pipeline, prio=0) */
static LDS union {
  p22_h8 x[2u][128u][5u]; /* 20,480 B (20 KB * 3 = 60 KB <= 64 KB -> 3 WGs/CU; 80 B/row = 0 bank conflicts) */
  float y[32u][128u];     /* 16,384 B */
} p22_f16w3_lds __attribute__((aligned(16)));

static inline __attribute__((always_inline)) void p22_q8w_128x128_f16m3_w3_body(
    const G u32 *qw, const G f16 *qs, const G u8 *xq, G float *y, u32 rows, u32 nb,
    const G float *bias, const G float *res, u32 T, u32 xs, u32 ys, u32 rs, const int nt_y) {
  const u32 n_tx = (T + 127u) >> 7u, n_ry = (rows + 127u) >> 7u;
  u32 tx = (u32)P22_RFL(wgid()), ry = (u32)P22_RFL(tokid());
  if (n_ry > 1u && n_tx >= 4u) {
    const u32 lin = ry * n_tx + tx;
    const u32 g_band = (nb <= 64u) ? 8u : 4u;
    const u32 blk = g_band * n_tx, b_id = lin / blk, rem = lin - b_id * blk;
    const u32 ry0 = b_id * g_band, g_sz = n_ry - ry0 < g_band ? n_ry - ry0 : g_band;
    ry = ry0 + (rem % g_sz); tx = rem / g_sz;
  }
  const u32 p0 = tx << 7u, rb = ry << 7u;
  if (p0 >= T || rb >= rows) return;
  const u32 npp = T - p0 < 128u ? T - p0 : 128u;
  const u32 t0 = tid(), w = (u32)P22_RFL(t0 >> 5u), l = lane(), c = l & 15u;
  const u32 rw = rb + w * 16u;
  const int row_ok = P22_RFL(rw < rows);
  const u32 r_my = rw + c, rr = r_my < rows ? r_my : rows - 1u;

  const G u8 *qw_b = (const G u8 *)qw;
  const G u8 *qs_b = (const G u8 *)qs;
  u32 w_off = rr * nb * 32u, s_off = rr * nb * 2u;
  const u32 pj = t0 >> 1u, hf = t0 & 1u;
  const G u8 *x_b = xq + (unsigned long)p0 * xs;
  const G u8 *xd_b = x_b + 32u * nb;
  u32 xd_off = (pj < npp ? pj : 0u) * xs;
  u32 xq_off = xd_off + hf * 16u;

  u32x4 rq = *(const G u32x4 *)(x_b + xq_off);
  float rd = *(const G float *)(xd_b + xd_off);
  {
    const qf_h16 _hx = qf_i8x16_to_h16(rq, qf_scale128(rd));
    p22_f16w3_lds.x[0][pj][hf * 2u + 0u] = p22_lo8(_hx);
    p22_f16w3_lds.x[0][pj][hf * 2u + 1u] = p22_hi8(_hx);
  }
  lbarrier();

  f8 acc0 = (f8)(0.0f), acc1 = (f8)(0.0f), acc2 = (f8)(0.0f), acc3 = (f8)(0.0f);
  f8 acc4 = (f8)(0.0f), acc5 = (f8)(0.0f), acc6 = (f8)(0.0f), acc7 = (f8)(0.0f);
  u32x4 wq0 = ((const G u32x4 *)(qw_b + w_off))[0], wq1 = ((const G u32x4 *)(qw_b + w_off))[1];
  f16 ws = *(const G f16 *)(qs_b + s_off);

  u32 bf = 0u;
  for (u32 kb0 = 0u; kb0 < nb; kb0++) {
    const int more = kb0 + 1u < nb;
    if (more) {
      xq_off += 32u; xd_off += 4u;
      rq = *(const G u32x4 *)(x_b + xq_off);
      rd = *(const G float *)(xd_b + xd_off);
    }
    if (row_ok) {
      const f16 wdk = ws * (f16)128.0f;
      if (more) { w_off += 32u; s_off += 2u; }
      ws = *(const G f16 *)(qs_b + s_off);
      const G u32x4 *pn = (const G u32x4 *)(qw_b + w_off);
      u32 ck = lane() & 15u; __asm__ volatile("" : "+v"(ck));
#define P22W3_LD(M_) p22_cat16(_xp[(M_) * 80u + 0u], _xp[(M_) * 80u + 1u])
#define P22W3_H(WQ_, KOFF_, IDX_) do { \
        const qf_h16 _bw = qf_i8x16_to_h16((WQ_), wdk); \
        (WQ_) = pn[IDX_]; \
        const LDSP p22_h8 *_xp = &p22_f16w3_lds.x[bf][ck][KOFF_]; \
        qf_h16 _a0 = P22W3_LD(0u), _a1 = P22W3_LD(1u); P22_SB(); \
        acc0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(_a0, _bw, acc0); P22_SB(); _a0 = P22W3_LD(2u); P22_SB(); \
        acc1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(_a1, _bw, acc1); P22_SB(); _a1 = P22W3_LD(3u); P22_SB(); \
        acc2 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(_a0, _bw, acc2); P22_SB(); _a0 = P22W3_LD(4u); P22_SB(); \
        acc3 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(_a1, _bw, acc3); P22_SB(); _a1 = P22W3_LD(5u); P22_SB(); \
        acc4 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(_a0, _bw, acc4); P22_SB(); _a0 = P22W3_LD(6u); P22_SB(); \
        acc5 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(_a1, _bw, acc5); P22_SB(); _a1 = P22W3_LD(7u); P22_SB(); \
        acc6 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(_a0, _bw, acc6); P22_SB(); \
        acc7 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(_a1, _bw, acc7); P22_SB(); \
      } while (0)
      P22W3_H(wq0, 0u, 0);
      P22W3_H(wq1, 2u, 1);
#undef P22W3_H
#undef P22W3_LD
    }
    if (more) {
      const qf_h16 _hx = qf_i8x16_to_h16(rq, qf_scale128(rd));
      p22_f16w3_lds.x[bf ^ 1u][pj][hf * 2u + 0u] = p22_lo8(_hx);
      p22_f16w3_lds.x[bf ^ 1u][pj][hf * 2u + 1u] = p22_hi8(_hx);
      lbarrier();
      bf ^= 1u;
    }
  }
  const u32 l_ep = lane(), h_ep = l_ep >> 4u, c_ep = l_ep & 15u;
  const float bv = (bias && rw + c_ep < rows) ? bias[rw + c_ep] : 0.0f;
  const u32 col_w = (w & 3u) * 32u + l_ep, r_out = rb + col_w, half_w = w >> 2u;
#define P22W3_EP(HP_, A0_, A1_) do { \
    const u32 _h0 = (HP_) * 32u; \
    if (_h0 < npp) { \
      const u32 _nh = npp - _h0 < 32u ? npp - _h0 : 32u; \
      lbarrier(); \
      _Pragma("unroll") for (u32 _v = 0u; _v < 8u; _v++) { \
        const u32 _p0 = 2u * _v + h_ep, _p1 = 16u + _p0; \
        if (_p0 < _nh) p22_f16w3_lds.y[_p0][16u * w + c_ep] = (A0_)[_v] + bv; \
        if (_p1 < _nh) p22_f16w3_lds.y[_p1][16u * w + c_ep] = (A1_)[_v] + bv; \
      } \
      lbarrier(); \
      if (r_out < rows) { \
        for (u32 _pj = half_w; _pj < _nh; _pj += 2u) { \
          const u32 _pid = p0 + _h0 + _pj; \
          float _val = p22_f16w3_lds.y[_pj][col_w]; \
          if (!nt_y && res) _val += res[(unsigned long)_pid * rs + r_out]; \
          G float *_dst = y + (unsigned long)_pid * ys + r_out; \
          if (nt_y) __builtin_nontemporal_store(_val, _dst); \
          else *_dst = _val; \
        } \
      } \
    } \
  } while (0)
  P22W3_EP(0u, acc0, acc1); P22W3_EP(1u, acc2, acc3); P22W3_EP(2u, acc4, acc5); P22W3_EP(3u, acc6, acc7);
#undef P22W3_EP
}
KERNEL ie_gemm_q8w_128x128_f16m3_w3(const G u32 *qw, const G f16 *qs, const G u8 *xq, G float *y, u32 rows, u32 nb,
                                    const G float *bias, const G float *res, u32 T, u32 xs, u32 ys, u32 rs) {
  p22_q8w_128x128_f16m3_w3_body(qw, qs, xq, y, rows, nb, bias, res, T, xs, ys, rs, 0);
}
KERNEL ie_gemm_q8w_128x128_f16m3_w3_nt(const G u32 *qw, const G f16 *qs, const G u8 *xq, G float *y, u32 rows, u32 nb,
                                       const G float *bias, const G float *res, u32 T, u32 xs, u32 ys, u32 rs) {
  p22_q8w_128x128_f16m3_w3_body(qw, qs, xq, y, rows, nb, bias, res, T, xs, ys, rs, 1);
}

/* 22B-1: ie_gemm_x8_gul_wl128_f16m (TP=128, KB=1, 20,480 B 80B-padded 0-conflict LDS, 112v/w=12 = FULL 3 WGs/CU) */
static LDS union {
  p22_h8 x[2u][128u][5u]; /* 20,480 B (3 WGs/CU, 0 LDS bank conflicts) */
  float y[32u][128u];     /* 16,384 B */
} p22_gul128_lds __attribute__((aligned(16)));

KERNEL ie_gemm_x8_gul_wl128_f16m(const G u32 *qw0, const G u16 *qs0, const G u8 *X, G u8 *MQ, u32 eff, u32 nb,
                                 const G u32 *list, const G u32 *offs, const G u32 *tiles, const G u32 *ntiles,
                                 u32 qwn, u32 qsn, u32 xs, u32 qstr, u32 xdiv, u32 kind) {
  const u32 tid_wl = (u32)P22_RFL(tokid());
  if (tid_wl >= (u32)P22_RFL(ntiles[0])) return;
  const u32 rb = (u32)P22_RFL(wgid()) * 64u;
  if (rb >= eff) return;
  const u32 e = (u32)P22_RFL(tiles[2u * tid_wl] & 0x7FFFFFFFu);
  const u32 pb = (u32)P22_RFL(tiles[2u * tid_wl + 1u]);
  const u32 p1 = (u32)P22_RFL(offs[e + 1u]);
  const u32 npp = p1 - pb < 128u ? p1 - pb : 128u;

  const u32 t0 = tid(), w = (u32)P22_RFL(t0 >> 5u), l = lane(), c = l & 15u;
  const u32 rw = (w >= 4u ? eff : 0u) + rb + (w & 3u) * 16u;
  const u32 tiled = (u32)P22_RFL(kind == IE_KIND_Q8T);
  const u32 wst = tiled ? 512u : 32u, sst = tiled ? 32u : 2u;
  const G u8 *qw = (const G u8 *)(qw0 + (unsigned long)e * qwn);
  const G u8 *qs = (const G u8 *)(qs0 + (unsigned long)e * qsn);
  const u32 rr = rw + c;
  const u32 bi = tiled ? ((rr >> 4u) * nb * 16u + (rr & 15u)) : (rr * nb);
  u32 w_off = bi << 5u, s_off = bi << 1u;

  const u32 pj = t0 >> 1u, hf = t0 & 1u;
  const u32 pid_x = list[pb + (pj < npp ? pj : 0u)];
  const G u8 *xd_b = X + 32u * nb;
  u32 xd_off = (pid_x / xdiv) * xs;
  u32 xq_off = xd_off + hf * 16u;

  u32x4 rq = *(const G u32x4 *)(X + xq_off);
  float rd = *(const G float *)(xd_b + xd_off);
  {
    const qf_h16 _hx = qf_i8x16_to_h16(rq, qf_scale128(rd));
    p22_gul128_lds.x[0][pj][hf * 2u + 0u] = p22_lo8(_hx);
    p22_gul128_lds.x[0][pj][hf * 2u + 1u] = p22_hi8(_hx);
  }
  lbarrier();

  f8 acc0 = (f8)(0.0f), acc1 = (f8)(0.0f), acc2 = (f8)(0.0f), acc3 = (f8)(0.0f);
  f8 acc4 = (f8)(0.0f), acc5 = (f8)(0.0f), acc6 = (f8)(0.0f), acc7 = (f8)(0.0f);
  u32x4 wq0 = ((const G u32x4 *)(qw + w_off))[0], wq1 = ((const G u32x4 *)(qw + w_off))[1];
  f16 ws = *(const G f16 *)(qs + s_off);
  const int do_m4 = P22_RFL(npp > 64u);

  u32 bf = 0u;
  if (do_m4) {
    for (u32 kb0 = 0u; kb0 < nb; kb0++) {
      const int more = kb0 + 1u < nb;
      if (more) {
        xq_off += 32u; xd_off += 4u;
        rq = *(const G u32x4 *)(X + xq_off);
        rd = *(const G float *)(xd_b + xd_off);
      }
      const f16 wdk = ws * (f16)128.0f;
      if (more) { w_off += wst; s_off += sst; }
      ws = *(const G f16 *)(qs + s_off);
      const G u32x4 *pn = (const G u32x4 *)(qw + w_off);
      u32 ck = lane() & 15u; __asm__ volatile("" : "+v"(ck));
#define P22G_LD(M_) p22_cat16(_xp[(M_) * 80u + 0u], _xp[(M_) * 80u + 1u])
#define P22G8_H(WQ_, KOFF_, IDX_) do { \
        const qf_h16 _bw = qf_i8x16_to_h16((WQ_), wdk); \
        (WQ_) = pn[IDX_]; \
        const LDSP p22_h8 *_xp = &p22_gul128_lds.x[bf][ck][KOFF_]; \
        qf_h16 _a0 = P22G_LD(0u), _a1 = P22G_LD(1u); P22_SB(); \
        acc0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(_a0, _bw, acc0); P22_SB(); _a0 = P22G_LD(2u); P22_SB(); \
        acc1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(_a1, _bw, acc1); P22_SB(); _a1 = P22G_LD(3u); P22_SB(); \
        acc2 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(_a0, _bw, acc2); P22_SB(); _a0 = P22G_LD(4u); P22_SB(); \
        acc3 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(_a1, _bw, acc3); P22_SB(); _a1 = P22G_LD(5u); P22_SB(); \
        acc4 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(_a0, _bw, acc4); P22_SB(); _a0 = P22G_LD(6u); P22_SB(); \
        acc5 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(_a1, _bw, acc5); P22_SB(); _a1 = P22G_LD(7u); P22_SB(); \
        acc6 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(_a0, _bw, acc6); P22_SB(); \
        acc7 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(_a1, _bw, acc7); P22_SB(); \
      } while (0)
      P22G8_H(wq0, 0u, 0);
      P22G8_H(wq1, 2u, 1);
#undef P22G8_H
      if (more) {
        const qf_h16 _hx = qf_i8x16_to_h16(rq, qf_scale128(rd));
        p22_gul128_lds.x[bf ^ 1u][pj][hf * 2u + 0u] = p22_lo8(_hx);
        p22_gul128_lds.x[bf ^ 1u][pj][hf * 2u + 1u] = p22_hi8(_hx);
        lbarrier();
        bf ^= 1u;
      }
    }
  } else {
    for (u32 kb0 = 0u; kb0 < nb; kb0++) {
      const int more = kb0 + 1u < nb;
      if (more) {
        xq_off += 32u; xd_off += 4u;
        rq = *(const G u32x4 *)(X + xq_off);
        rd = *(const G float *)(xd_b + xd_off);
      }
      const f16 wdk = ws * (f16)128.0f;
      if (more) { w_off += wst; s_off += sst; }
      ws = *(const G f16 *)(qs + s_off);
      const G u32x4 *pn = (const G u32x4 *)(qw + w_off);
      u32 ck = lane() & 15u; __asm__ volatile("" : "+v"(ck));
#define P22G4_H(WQ_, KOFF_, IDX_) do { \
        const qf_h16 _bw = qf_i8x16_to_h16((WQ_), wdk); \
        (WQ_) = pn[IDX_]; \
        const LDSP p22_h8 *_xp = &p22_gul128_lds.x[bf][ck][KOFF_]; \
        qf_h16 _a0 = P22G_LD(0u), _a1 = P22G_LD(1u); P22_SB(); \
        acc0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(_a0, _bw, acc0); P22_SB(); _a0 = P22G_LD(2u); P22_SB(); \
        acc1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(_a1, _bw, acc1); P22_SB(); _a1 = P22G_LD(3u); P22_SB(); \
        acc2 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(_a0, _bw, acc2); P22_SB(); \
        acc3 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(_a1, _bw, acc3); P22_SB(); \
      } while (0)
      P22G4_H(wq0, 0u, 0);
      P22G4_H(wq1, 2u, 1);
#undef P22G4_H
#undef P22G_LD
      if (more) {
        const qf_h16 _hx = qf_i8x16_to_h16(rq, qf_scale128(rd));
        p22_gul128_lds.x[bf ^ 1u][pj][hf * 2u + 0u] = p22_lo8(_hx);
        p22_gul128_lds.x[bf ^ 1u][pj][hf * 2u + 1u] = p22_hi8(_hx);
        lbarrier();
        bf ^= 1u;
      }
    }
  }

  const u32 l_ep = lane(), h_ep = l_ep >> 4u, c_ep = l_ep & 15u;
  const u32 blk = w & 1u, wtok = w >> 1u, b_idx = (rb >> 5u) + blk, nb_eff = eff >> 5u;
#define P22G_EP(HP_, A0_, A1_) do { \
    const u32 _h0 = (HP_) * 32u; \
    if (_h0 < npp) { \
      const u32 _nh = npp - _h0 < 32u ? npp - _h0 : 32u; \
      lbarrier(); \
      _Pragma("unroll") for (u32 _v = 0u; _v < 8u; _v++) { \
        const u32 _p0 = 2u * _v + h_ep, _p1 = 16u + _p0; \
        if (_p0 < _nh) p22_gul128_lds.y[_p0][16u * w + c_ep] = (A0_)[_v]; \
        if (_p1 < _nh) p22_gul128_lds.y[_p1][16u * w + c_ep] = (A1_)[_v]; \
      } \
      lbarrier(); \
      for (u32 _pj = wtok; _pj < _nh; _pj += 4u) { \
        const u32 _pid = list[pb + _h0 + _pj]; \
        const float _g = p22_gul128_lds.y[_pj][32u * blk + l_ep]; \
        const float _u = p22_gul128_lds.y[_pj][64u + 32u * blk + l_ep]; \
        const float _v = _g / (1.0f + __builtin_expf(-_g)) * _u; \
        quant_wave(_v, b_idx, MQ + (unsigned long)_pid * qstr, nb_eff); \
      } \
    } \
  } while (0)
  P22G_EP(0u, acc0, acc1); P22G_EP(1u, acc2, acc3); P22G_EP(2u, acc4, acc5); P22G_EP(3u, acc6, acc7);
#undef P22G_EP
}

/* 22B-2: ie_gemm_x8_f16w_wl128_f16m[_nt] (TP=128, KB=1, 20,480 B 80B-padded 0-conflict LDS, 112v/w=12 = FULL 3 WGs/CU) */
static LDS union {
  p22_h8 x[2u][128u][5u]; /* 20,480 B (3 WGs/CU, 0 LDS bank conflicts) */
  f16 y[64u][128u];       /* 16,384 B */
} p22_dn128_lds __attribute__((aligned(16)));

static inline __attribute__((always_inline)) void p22_x8_f16w_wl128_f16m_body(
    const G u32 *qw0, const G u16 *qs0, const G u8 *X, G u8 *Y, u32 rows, u32 nb,
    const G u32 *list, const G u32 *offs, const G u32 *tiles, const G u32 *ntiles,
    u32 qwn, u32 qsn, u32 xs, u32 ys, u32 xdiv, u32 kind, const int nt_y) {
  const u32 tid_wl = (u32)P22_RFL(tokid());
  if (tid_wl >= (u32)P22_RFL(ntiles[0])) return;
  const u32 rb = (u32)P22_RFL(wgid()) * 128u;
  if (rb >= rows) return;
  const u32 e = (u32)P22_RFL(tiles[2u * tid_wl] & 0x7FFFFFFFu);
  const u32 pb = (u32)P22_RFL(tiles[2u * tid_wl + 1u]);
  const u32 p1 = (u32)P22_RFL(offs[e + 1u]);
  const u32 npp = p1 - pb < 128u ? p1 - pb : 128u;

  const u32 t0 = tid(), w = (u32)P22_RFL(t0 >> 5u), l = lane(), c = l & 15u;
  const u32 rw = rb + w * 16u;
  const int row_ok = P22_RFL(rw < rows);
  const u32 tiled = (u32)P22_RFL(kind == IE_KIND_Q8T);
  const u32 wst = tiled ? 512u : 32u, sst = tiled ? 32u : 2u;
  const G u8 *qw = (const G u8 *)(qw0 + (unsigned long)e * qwn);
  const G u8 *qs = (const G u8 *)(qs0 + (unsigned long)e * qsn);
  const u32 rr = rw + c < rows ? rw + c : rows - 1u;
  const u32 bi = tiled ? ((rr >> 4u) * nb * 16u + (rr & 15u)) : (rr * nb);
  u32 w_off = bi << 5u, s_off = bi << 1u;

  const u32 pj = t0 >> 1u, hf = t0 & 1u;
  const u32 pid_x = list[pb + (pj < npp ? pj : 0u)];
  const G u8 *xd_b = X + 32u * nb;
  u32 xd_off = (pid_x / xdiv) * xs;
  u32 xq_off = xd_off + hf * 16u;

  u32x4 rq = *(const G u32x4 *)(X + xq_off);
  float rd = *(const G float *)(xd_b + xd_off);
  {
    const qf_h16 _hx = qf_i8x16_to_h16(rq, qf_scale128(rd));
    p22_dn128_lds.x[0][pj][hf * 2u + 0u] = p22_lo8(_hx);
    p22_dn128_lds.x[0][pj][hf * 2u + 1u] = p22_hi8(_hx);
  }
  lbarrier();

  f8 acc0 = (f8)(0.0f), acc1 = (f8)(0.0f), acc2 = (f8)(0.0f), acc3 = (f8)(0.0f);
  f8 acc4 = (f8)(0.0f), acc5 = (f8)(0.0f), acc6 = (f8)(0.0f), acc7 = (f8)(0.0f);
  u32x4 wq0 = ((const G u32x4 *)(qw + w_off))[0], wq1 = ((const G u32x4 *)(qw + w_off))[1];
  f16 ws = *(const G f16 *)(qs + s_off);
  const int do_m4 = P22_RFL(npp > 64u);

  u32 bf = 0u;
  if (do_m4) {
    for (u32 kb0 = 0u; kb0 < nb; kb0++) {
      const int more = kb0 + 1u < nb;
      if (more) {
        xq_off += 32u; xd_off += 4u;
        rq = *(const G u32x4 *)(X + xq_off);
        rd = *(const G float *)(xd_b + xd_off);
      }
      if (row_ok) {
        const f16 wdk = ws * (f16)128.0f;
        if (more) { w_off += wst; s_off += sst; }
        ws = *(const G f16 *)(qs + s_off);
        const G u32x4 *pn = (const G u32x4 *)(qw + w_off);
        u32 ck = lane() & 15u; __asm__ volatile("" : "+v"(ck));
#define P22D_LD(M_) p22_cat16(_xp[(M_) * 80u + 0u], _xp[(M_) * 80u + 1u])
#define P22D8_H(WQ_, KOFF_, IDX_) do { \
          const qf_h16 _bw = qf_i8x16_to_h16((WQ_), wdk); \
          (WQ_) = pn[IDX_]; \
          const LDSP p22_h8 *_xp = &p22_dn128_lds.x[bf][ck][KOFF_]; \
          qf_h16 _a0 = P22D_LD(0u), _a1 = P22D_LD(1u); P22_SB(); \
          acc0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(_a0, _bw, acc0); P22_SB(); _a0 = P22D_LD(2u); P22_SB(); \
          acc1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(_a1, _bw, acc1); P22_SB(); _a1 = P22D_LD(3u); P22_SB(); \
          acc2 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(_a0, _bw, acc2); P22_SB(); _a0 = P22D_LD(4u); P22_SB(); \
          acc3 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(_a1, _bw, acc3); P22_SB(); _a1 = P22D_LD(5u); P22_SB(); \
          acc4 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(_a0, _bw, acc4); P22_SB(); _a0 = P22D_LD(6u); P22_SB(); \
          acc5 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(_a1, _bw, acc5); P22_SB(); _a1 = P22D_LD(7u); P22_SB(); \
          acc6 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(_a0, _bw, acc6); P22_SB(); \
          acc7 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(_a1, _bw, acc7); P22_SB(); \
        } while (0)
        P22D8_H(wq0, 0u, 0);
        P22D8_H(wq1, 2u, 1);
#undef P22D8_H
      }
      if (more) {
        const qf_h16 _hx = qf_i8x16_to_h16(rq, qf_scale128(rd));
        p22_dn128_lds.x[bf ^ 1u][pj][hf * 2u + 0u] = p22_lo8(_hx);
        p22_dn128_lds.x[bf ^ 1u][pj][hf * 2u + 1u] = p22_hi8(_hx);
        lbarrier();
        bf ^= 1u;
      }
    }
  } else {
    for (u32 kb0 = 0u; kb0 < nb; kb0++) {
      const int more = kb0 + 1u < nb;
      if (more) {
        xq_off += 32u; xd_off += 4u;
        rq = *(const G u32x4 *)(X + xq_off);
        rd = *(const G float *)(xd_b + xd_off);
      }
      if (row_ok) {
        const f16 wdk = ws * (f16)128.0f;
        if (more) { w_off += wst; s_off += sst; }
        ws = *(const G f16 *)(qs + s_off);
        const G u32x4 *pn = (const G u32x4 *)(qw + w_off);
        u32 ck = lane() & 15u; __asm__ volatile("" : "+v"(ck));
#define P22D4_H(WQ_, KOFF_, IDX_) do { \
          const qf_h16 _bw = qf_i8x16_to_h16((WQ_), wdk); \
          (WQ_) = pn[IDX_]; \
          const LDSP p22_h8 *_xp = &p22_dn128_lds.x[bf][ck][KOFF_]; \
          qf_h16 _a0 = P22D_LD(0u), _a1 = P22D_LD(1u); P22_SB(); \
          acc0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(_a0, _bw, acc0); P22_SB(); _a0 = P22D_LD(2u); P22_SB(); \
          acc1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(_a1, _bw, acc1); P22_SB(); _a1 = P22D_LD(3u); P22_SB(); \
          acc2 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(_a0, _bw, acc2); P22_SB(); \
          acc3 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(_a1, _bw, acc3); P22_SB(); \
        } while (0)
        P22D4_H(wq0, 0u, 0);
        P22D4_H(wq1, 2u, 1);
#undef P22D4_H
#undef P22D_LD
      }
      if (more) {
        const qf_h16 _hx = qf_i8x16_to_h16(rq, qf_scale128(rd));
        p22_dn128_lds.x[bf ^ 1u][pj][hf * 2u + 0u] = p22_lo8(_hx);
        p22_dn128_lds.x[bf ^ 1u][pj][hf * 2u + 1u] = p22_hi8(_hx);
        lbarrier();
        bf ^= 1u;
      }
    }
  }

  const u32 l_ep = lane(), h_ep = l_ep >> 4u, c_ep = l_ep & 15u;
  const u32 c4 = l_ep * 4u, r_out4 = rb + c4;
#define P22D_EP(HP_, A0_, A1_, A2_, A3_) do { \
    const u32 _h0 = (HP_) * 64u; \
    if (_h0 < npp) { \
      const u32 _nh = npp - _h0 < 64u ? npp - _h0 : 64u; \
      lbarrier(); \
      _Pragma("unroll") for (u32 _v = 0u; _v < 8u; _v++) { \
        const u32 _p0 = 2u * _v + h_ep, _p1 = 16u + _p0, _p2 = 32u + _p0, _p3 = 48u + _p0; \
        if (_p0 < _nh) p22_dn128_lds.y[_p0][16u * w + c_ep] = (f16)__builtin_fminf(__builtin_fmaxf((A0_)[_v], -65504.0f), 65504.0f); \
        if (_p1 < _nh) p22_dn128_lds.y[_p1][16u * w + c_ep] = (f16)__builtin_fminf(__builtin_fmaxf((A1_)[_v], -65504.0f), 65504.0f); \
        if (_p2 < _nh) p22_dn128_lds.y[_p2][16u * w + c_ep] = (f16)__builtin_fminf(__builtin_fmaxf((A2_)[_v], -65504.0f), 65504.0f); \
        if (_p3 < _nh) p22_dn128_lds.y[_p3][16u * w + c_ep] = (f16)__builtin_fminf(__builtin_fmaxf((A3_)[_v], -65504.0f), 65504.0f); \
      } \
      lbarrier(); \
      if (r_out4 < rows) { \
        for (u32 _pj = w; _pj < _nh; _pj += 8u) { \
          const u32 _pid = list[pb + _h0 + _pj]; \
          G dwf17_h4 *_dst = (G dwf17_h4 *)((G f16 *)(Y + (unsigned long)_pid * ys) + r_out4); \
          const dwf17_h4 _v4 = *(const LDSP dwf17_h4 *)&p22_dn128_lds.y[_pj][c4]; \
          if (nt_y) __builtin_nontemporal_store(_v4, _dst); \
          else *_dst = _v4; \
        } \
      } \
    } \
  } while (0)
  P22D_EP(0u, acc0, acc1, acc2, acc3); P22D_EP(1u, acc4, acc5, acc6, acc7);
#undef P22D_EP
}
KERNEL ie_gemm_x8_f16w_wl128_f16m(const G u32 *qw0, const G u16 *qs0, const G u8 *X, G u8 *Y, u32 rows, u32 nb,
                                  const G u32 *list, const G u32 *offs, const G u32 *tiles, const G u32 *ntiles,
                                  u32 qwn, u32 qsn, u32 xs, u32 ys, u32 xdiv, u32 kind) {
  p22_x8_f16w_wl128_f16m_body(qw0, qs0, X, Y, rows, nb, list, offs, tiles, ntiles, qwn, qsn, xs, ys, xdiv, kind, 0);
}
KERNEL ie_gemm_x8_f16w_wl128_f16m_nt(const G u32 *qw0, const G u16 *qs0, const G u8 *X, G u8 *Y, u32 rows, u32 nb,
                                     const G u32 *list, const G u32 *offs, const G u32 *tiles, const G u32 *ntiles,
                                     u32 qwn, u32 qsn, u32 xs, u32 ys, u32 xdiv, u32 kind) {
  p22_x8_f16w_wl128_f16m_body(qw0, qs0, X, Y, rows, nb, list, offs, tiles, ntiles, qwn, qsn, xs, ys, xdiv, kind, 1);
}
#endif
/* === PATCH 23: Zero-Cross-Stall KB=2 32KB 0-Bank-Conflict LDS + lgkmcnt(4) === */
#if defined(__GFX11__) && !defined(X8_SFX)
#define P23_RFL(x) __builtin_amdgcn_readfirstlane((int)(x))
#define P23_SB() __builtin_amdgcn_sched_barrier(0)
typedef f16 p23_h2 __attribute__((ext_vector_type(2)));
#define P23_WAIT_W(w0_, w1_, w2_, w3_, s0_, s1_) \
  __asm__ volatile("" : "+v"(w0_), "+v"(w1_), "+v"(w2_), "+v"(w3_), "+v"(s0_), "+v"(s1_))
#define P23_WAIT_W1(w0_, w1_, w2_, w3_, s01_) \
  __asm__ volatile("" : "+v"(w0_), "+v"(w1_), "+v"(w2_), "+v"(w3_), "+v"(s01_))
#define P23_WAIT_X(q0_, q1_, d0_, d1_) \
  __asm__ volatile("" : "+v"(q0_), "+v"(q1_), "+v"(d0_), "+v"(d1_))

/* 23A: ie_gemm_q8w_128x128_f16m4[_nt] - KB=2 32,768 B 0-bank-conflict LDS, lgkmcnt(4),
 * zero vmcnt(0) W<->X cross-stalls (W hidden across X-dequant+ds_store+barrier; X hidden across 32 WMMAs) */
static LDS union {
  p22_h8 x[2u][128u][8u]; /* 32,768 B: [bf][t][chunk8 ^ (t & 7)] -> 0 bank conflicts */
  float y[32u][128u];     /* 16,384 B */
} p23_f16m4_lds __attribute__((aligned(16)));

static inline __attribute__((always_inline)) void p23_q8w_128x128_f16m4_body(
    const G u32 *qw, const G f16 *qs, const G u8 *xq, G float *y, u32 rows, u32 nb,
    const G float *bias, const G float *res, u32 T, u32 xs, u32 ys, u32 rs, const int nt_y) {
  const u32 n_tx = (T + 127u) >> 7u, n_ry = (rows + 127u) >> 7u;
  u32 tx = (u32)P23_RFL(wgid()), ry = (u32)P23_RFL(tokid());
  if (n_ry > 1u && n_tx >= 4u) {
    const u32 lin = ry * n_tx + tx;
    const u32 g_band = (nb <= 64u) ? 8u : 4u;
    const u32 blk = g_band * n_tx, b_id = lin / blk, rem = lin - b_id * blk;
    const u32 ry0 = b_id * g_band, g_sz = n_ry - ry0 < g_band ? n_ry - ry0 : g_band;
    ry = ry0 + (rem % g_sz); tx = rem / g_sz;
  }
  const u32 p0 = tx << 7u, rb = ry << 7u;
  if (p0 >= T || rb >= rows) return;
  const u32 npp = T - p0 < 128u ? T - p0 : 128u;
  const u32 t0 = tid(), w = (u32)P23_RFL(t0 >> 5u), l = lane(), c = l & 15u;
  const u32 rw = rb + w * 16u;
  const int row_ok = P23_RFL(rw < rows);
  const u32 r_my = rw + c, rr = r_my < rows ? r_my : rows - 1u;

  const G u8 *qw_b = (const G u8 *)qw;
  const G u8 *qs_b = (const G u8 *)qs;
  u32 w_off = rr * nb * 32u, s_off = rr * nb * 2u;
  const u32 pj = t0 >> 1u, hf = t0 & 1u, pj7 = pj & 7u;
  const G u8 *x_b = xq + (unsigned long)p0 * xs;
  const G u8 *xd_b = x_b + 32u * nb;
  u32 xd_off = (pj < npp ? pj : 0u) * xs;
  u32 xq_off = xd_off + hf * 16u;

  u32x4 wq0 = (u32x4)(0u), wq1 = (u32x4)(0u), wq2 = (u32x4)(0u), wq3 = (u32x4)(0u);
  p23_h2 ws01 = (p23_h2)((f16)0.0f);
  {
    const u32x4 rq0 = *(const G u32x4 *)(x_b + xq_off), rq1 = *(const G u32x4 *)(x_b + xq_off + 32u);
    const float rd0 = *(const G float *)(xd_b + xd_off), rd1 = *(const G float *)(xd_b + xd_off + 4u);
    const qf_h16 h0 = qf_i8x16_to_h16(rq0, qf_scale128(rd0));
    const qf_h16 h1 = qf_i8x16_to_h16(rq1, qf_scale128(rd1));
    if (row_ok) {
      const G u32x4 *p0w = (const G u32x4 *)(qw_b + w_off);
      wq0 = p0w[0]; wq1 = p0w[1]; wq2 = p0w[2]; wq3 = p0w[3];
      ws01 = *(const G p23_h2 *)(qs_b + s_off);
    }
    p23_f16m4_lds.x[0][pj][(hf * 2u + 0u) ^ pj7] = p22_lo8(h0);
    p23_f16m4_lds.x[0][pj][(hf * 2u + 1u) ^ pj7] = p22_hi8(h0);
    p23_f16m4_lds.x[0][pj][(4u + hf * 2u + 0u) ^ pj7] = p22_lo8(h1);
    p23_f16m4_lds.x[0][pj][(4u + hf * 2u + 1u) ^ pj7] = p22_hi8(h1);
  }
  lbarrier();

  f8 acc0 = (f8)(0.0f), acc1 = (f8)(0.0f), acc2 = (f8)(0.0f), acc3 = (f8)(0.0f);
  f8 acc4 = (f8)(0.0f), acc5 = (f8)(0.0f), acc6 = (f8)(0.0f), acc7 = (f8)(0.0f);

  u32 bf = 0u;
  for (u32 kb0 = 0u; kb0 < nb; kb0 += 2u) {
    const int more = (kb0 + 2u < nb);
    if (row_ok) P23_WAIT_W1(wq0, wq1, wq2, wq3, ws01);
    P23_SB();
    u32x4 rq0 = (u32x4)(0u), rq1 = (u32x4)(0u);
    float rd0 = 0.0f, rd1 = 0.0f;
    if (more) {
      xq_off += 64u; xd_off += 8u;
      rq0 = *(const G u32x4 *)(x_b + xq_off);
      rq1 = *(const G u32x4 *)(x_b + xq_off + 32u);
      rd0 = *(const G float *)(xd_b + xd_off);
      rd1 = *(const G float *)(xd_b + xd_off + 4u);
    }
    P23_SB();
    if (row_ok) {
      const f16 wdk0 = ws01[0] * (f16)128.0f, wdk1 = ws01[1] * (f16)128.0f;
      u32 ck = lane() & 15u; __asm__ volatile("" : "+v"(ck));
      const u32 c7 = ck & 7u;
#define P23F_LD(OFF_) p22_cat16(_xlo[(OFF_)], _xhi[(OFF_)])
#define P23F_W8(BW_, KH_) do { \
        const qf_h16 _bw = (BW_); \
        const LDSP p22_h8 *_xlo = &p23_f16m4_lds.x[bf][ck][((KH_) * 2u + 0u) ^ c7]; \
        const LDSP p22_h8 *_xhi = &p23_f16m4_lds.x[bf][ck][((KH_) * 2u + 1u) ^ c7]; \
        qf_h16 _a0 = P23F_LD(0u), _a1 = P23F_LD(128u); P23_SB(); \
        acc0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(_a0, _bw, acc0); _a0 = P23F_LD(256u); P23_SB(); \
        acc1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(_a1, _bw, acc1); _a1 = P23F_LD(384u); P23_SB(); \
        acc2 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(_a0, _bw, acc2); _a0 = P23F_LD(512u); P23_SB(); \
        acc3 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(_a1, _bw, acc3); _a1 = P23F_LD(640u); P23_SB(); \
        acc4 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(_a0, _bw, acc4); _a0 = P23F_LD(768u); P23_SB(); \
        acc5 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(_a1, _bw, acc5); _a1 = P23F_LD(896u); P23_SB(); \
        acc6 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(_a0, _bw, acc6); P23_SB(); \
        acc7 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(_a1, _bw, acc7); P23_SB(); \
      } while (0)
      P23F_W8(qf_i8x16_to_h16(wq0, wdk0), 0u);
      P23F_W8(qf_i8x16_to_h16(wq1, wdk0), 1u);
      P23F_W8(qf_i8x16_to_h16(wq2, wdk1), 2u);
      P23F_W8(qf_i8x16_to_h16(wq3, wdk1), 3u);
#undef P23F_W8
#undef P23F_LD
    }
    P23_SB();
    if (more) {
      P23_WAIT_X(rq0, rq1, rd0, rd1);
      P23_SB();
      if (row_ok) {
        w_off += 64u; s_off += 4u;
        const G u32x4 *pn = (const G u32x4 *)(qw_b + w_off);
        wq0 = pn[0]; wq1 = pn[1]; wq2 = pn[2]; wq3 = pn[3];
        ws01 = *(const G p23_h2 *)(qs_b + s_off);
      }
      P23_SB();
      const qf_h16 h0 = qf_i8x16_to_h16(rq0, qf_scale128(rd0));
      const qf_h16 h1 = qf_i8x16_to_h16(rq1, qf_scale128(rd1));
      p23_f16m4_lds.x[bf ^ 1u][pj][(hf * 2u + 0u) ^ pj7] = p22_lo8(h0);
      p23_f16m4_lds.x[bf ^ 1u][pj][(hf * 2u + 1u) ^ pj7] = p22_hi8(h0);
      p23_f16m4_lds.x[bf ^ 1u][pj][(4u + hf * 2u + 0u) ^ pj7] = p22_lo8(h1);
      p23_f16m4_lds.x[bf ^ 1u][pj][(4u + hf * 2u + 1u) ^ pj7] = p22_hi8(h1);
      lbarrier();
      bf ^= 1u;
    }
  }
  const u32 l_ep = lane(), h_ep = l_ep >> 4u, c_ep = l_ep & 15u;
  const float bv = (bias && rw + c_ep < rows) ? bias[rw + c_ep] : 0.0f;
  const u32 col_w = (w & 3u) * 32u + l_ep, r_out = rb + col_w, half_w = w >> 2u;
#define P23F_EP(HP_, A0_, A1_) do { \
    const u32 _h0 = (HP_) * 32u; \
    if (_h0 < npp) { \
      const u32 _nh = npp - _h0 < 32u ? npp - _h0 : 32u; \
      lbarrier(); \
      _Pragma("unroll") for (u32 _v = 0u; _v < 8u; _v++) { \
        const u32 _p0 = 2u * _v + h_ep, _p1 = 16u + _p0; \
        if (_p0 < _nh) p23_f16m4_lds.y[_p0][16u * w + c_ep] = (A0_)[_v] + bv; \
        if (_p1 < _nh) p23_f16m4_lds.y[_p1][16u * w + c_ep] = (A1_)[_v] + bv; \
      } \
      lbarrier(); \
      if (r_out < rows) { \
        for (u32 _pj = half_w; _pj < _nh; _pj += 2u) { \
          const u32 _pid = p0 + _h0 + _pj; \
          float _val = p23_f16m4_lds.y[_pj][col_w]; \
          if (!nt_y && res) _val += res[(unsigned long)_pid * rs + r_out]; \
          G float *_dst = y + (unsigned long)_pid * ys + r_out; \
          if (nt_y) __builtin_nontemporal_store(_val, _dst); \
          else *_dst = _val; \
        } \
      } \
    } \
  } while (0)
  P23F_EP(0u, acc0, acc1); P23F_EP(1u, acc2, acc3); P23F_EP(2u, acc4, acc5); P23F_EP(3u, acc6, acc7);
#undef P23F_EP
}
KERNEL ie_gemm_q8w_128x128_f16m4(const G u32 *qw, const G f16 *qs, const G u8 *xq, G float *y, u32 rows, u32 nb,
                                 const G float *bias, const G float *res, u32 T, u32 xs, u32 ys, u32 rs) {
  p23_q8w_128x128_f16m4_body(qw, qs, xq, y, rows, nb, bias, res, T, xs, ys, rs, 0);
}
KERNEL ie_gemm_q8w_128x128_f16m4_nt(const G u32 *qw, const G f16 *qs, const G u8 *xq, G float *y, u32 rows, u32 nb,
                                    const G float *bias, const G float *res, u32 T, u32 xs, u32 ys, u32 rs) {
  p23_q8w_128x128_f16m4_body(qw, qs, xq, y, rows, nb, bias, res, T, xs, ys, rs, 1);
}

/* 23B: ie_gemm_x8_gul_wl128_f16m_kb2 - TP=128 (~40% fewer DRAM weight reads) + KB=2 32,768 B
 * 0-bank-conflict LDS + lgkmcnt(4) + zero vmcnt(0) cross-stalls + split uniform do_m4! */
static LDS union {
  p22_h8 x[2u][128u][8u]; /* 32,768 B -> 2 WGs/CU, 0 bank conflicts */
  float y[32u][128u];     /* 16,384 B */
} p23_gul128_lds __attribute__((aligned(16)));

KERNEL ie_gemm_x8_gul_wl128_f16m_kb2(const G u32 *qw0, const G u16 *qs0, const G u8 *X, G u8 *MQ, u32 eff, u32 nb,
                                     const G u32 *list, const G u32 *offs, const G u32 *tiles, const G u32 *ntiles,
                                     u32 qwn, u32 qsn, u32 xs, u32 qstr, u32 xdiv, u32 kind) {
  const u32 tid_wl = (u32)P23_RFL(tokid());
  if (tid_wl >= (u32)P23_RFL(ntiles[0])) return;
  const u32 rb = (u32)P23_RFL(wgid()) * 64u;
  if (rb >= eff) return;
  const u32 e = (u32)P23_RFL(tiles[2u * tid_wl] & 0x7FFFFFFFu);
  const u32 pb = (u32)P23_RFL(tiles[2u * tid_wl + 1u]);
  const u32 p1 = (u32)P23_RFL(offs[e + 1u]);
  const u32 npp = p1 - pb < 128u ? p1 - pb : 128u;

  const u32 t0 = tid(), w = (u32)P23_RFL(t0 >> 5u), l = lane(), c = l & 15u;
  const u32 rw = (w >= 4u ? eff : 0u) + rb + (w & 3u) * 16u;
  const u32 tiled = (u32)P23_RFL(kind == IE_KIND_Q8T);
  const u32 wst = tiled ? 512u : 32u, sst = tiled ? 32u : 2u;
  const G u8 *qw = (const G u8 *)(qw0 + (unsigned long)e * qwn);
  const G u8 *qs = (const G u8 *)(qs0 + (unsigned long)e * qsn);
  const u32 rr = rw + c;
  const u32 bi = tiled ? ((rr >> 4u) * nb * 16u + (rr & 15u)) : (rr * nb);
  u32 w_off = bi << 5u, s_off = bi << 1u;

  const u32 pj = t0 >> 1u, hf = t0 & 1u, pj7 = pj & 7u;
  const u32 pid_x = list[pb + (pj < npp ? pj : 0u)];
  const G u8 *xd_b = X + 32u * nb;
  u32 xd_off = (pid_x / xdiv) * xs;
  u32 xq_off = xd_off + hf * 16u;

  u32x4 wq0, wq1, wq2, wq3;
  f16 ws0, ws1;
  {
    const u32x4 rq0 = *(const G u32x4 *)(X + xq_off), rq1 = *(const G u32x4 *)(X + xq_off + 32u);
    const float rd0 = *(const G float *)(xd_b + xd_off), rd1 = *(const G float *)(xd_b + xd_off + 4u);
    const qf_h16 h0 = qf_i8x16_to_h16(rq0, qf_scale128(rd0));
    const qf_h16 h1 = qf_i8x16_to_h16(rq1, qf_scale128(rd1));
    const G u32x4 *p0w = (const G u32x4 *)(qw + w_off);
    const G u32x4 *p1w = (const G u32x4 *)(qw + (u32)(w_off + wst));
    wq0 = p0w[0]; wq1 = p0w[1]; wq2 = p1w[0]; wq3 = p1w[1];
    ws0 = *(const G f16 *)(qs + s_off); ws1 = *(const G f16 *)(qs + (u32)(s_off + sst));
    p23_gul128_lds.x[0][pj][(hf * 2u + 0u) ^ pj7] = p22_lo8(h0);
    p23_gul128_lds.x[0][pj][(hf * 2u + 1u) ^ pj7] = p22_hi8(h0);
    p23_gul128_lds.x[0][pj][(4u + hf * 2u + 0u) ^ pj7] = p22_lo8(h1);
    p23_gul128_lds.x[0][pj][(4u + hf * 2u + 1u) ^ pj7] = p22_hi8(h1);
  }
  lbarrier();

  f8 acc0 = (f8)(0.0f), acc1 = (f8)(0.0f), acc2 = (f8)(0.0f), acc3 = (f8)(0.0f);
  f8 acc4 = (f8)(0.0f), acc5 = (f8)(0.0f), acc6 = (f8)(0.0f), acc7 = (f8)(0.0f);
  const int do_m4 = P23_RFL(npp > 64u);
  const u32 w_step = wst << 1u, s_step = sst << 1u;

  u32 bf = 0u;
  if (do_m4) {
    for (u32 kb0 = 0u; kb0 < nb; kb0 += 2u) {
      const int more = (kb0 + 2u < nb);
      P23_WAIT_W(wq0, wq1, wq2, wq3, ws0, ws1);
      P23_SB();
      u32x4 rq0 = (u32x4)(0u), rq1 = (u32x4)(0u);
      float rd0 = 0.0f, rd1 = 0.0f;
      if (more) {
        xq_off += 64u; xd_off += 8u;
        rq0 = *(const G u32x4 *)(X + xq_off);
        rq1 = *(const G u32x4 *)(X + xq_off + 32u);
        rd0 = *(const G float *)(xd_b + xd_off);
        rd1 = *(const G float *)(xd_b + xd_off + 4u);
      }
      P23_SB();
      {
        const f16 wdk0 = ws0 * (f16)128.0f, wdk1 = ws1 * (f16)128.0f;
        u32 ck = lane() & 15u; __asm__ volatile("" : "+v"(ck));
        const u32 c7 = ck & 7u;
#define P23G_LD(OFF_) p22_cat16(_xlo[(OFF_)], _xhi[(OFF_)])
#define P23G_W8(BW_, KH_) do { \
          const qf_h16 _bw = (BW_); \
          const LDSP p22_h8 *_xlo = &p23_gul128_lds.x[bf][ck][((KH_) * 2u + 0u) ^ c7]; \
          const LDSP p22_h8 *_xhi = &p23_gul128_lds.x[bf][ck][((KH_) * 2u + 1u) ^ c7]; \
          qf_h16 _a0 = P23G_LD(0u), _a1 = P23G_LD(128u); P23_SB(); \
          acc0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(_a0, _bw, acc0); _a0 = P23G_LD(256u); P23_SB(); \
          acc1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(_a1, _bw, acc1); _a1 = P23G_LD(384u); P23_SB(); \
          acc2 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(_a0, _bw, acc2); _a0 = P23G_LD(512u); P23_SB(); \
          acc3 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(_a1, _bw, acc3); _a1 = P23G_LD(640u); P23_SB(); \
          acc4 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(_a0, _bw, acc4); _a0 = P23G_LD(768u); P23_SB(); \
          acc5 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(_a1, _bw, acc5); _a1 = P23G_LD(896u); P23_SB(); \
          acc6 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(_a0, _bw, acc6); P23_SB(); \
          acc7 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(_a1, _bw, acc7); P23_SB(); \
        } while (0)
        P23G_W8(qf_i8x16_to_h16(wq0, wdk0), 0u);
        P23G_W8(qf_i8x16_to_h16(wq1, wdk0), 1u);
        P23G_W8(qf_i8x16_to_h16(wq2, wdk1), 2u);
        P23G_W8(qf_i8x16_to_h16(wq3, wdk1), 3u);
#undef P23G_W8
      }
      P23_SB();
      if (more) {
        P23_WAIT_X(rq0, rq1, rd0, rd1);
        P23_SB();
        w_off += w_step; s_off += s_step;
        const G u32x4 *p0w = (const G u32x4 *)(qw + w_off);
        const G u32x4 *p1w = (const G u32x4 *)(qw + (u32)(w_off + wst));
        wq0 = p0w[0]; wq1 = p0w[1]; wq2 = p1w[0]; wq3 = p1w[1];
        ws0 = *(const G f16 *)(qs + s_off); ws1 = *(const G f16 *)(qs + (u32)(s_off + sst));
        P23_SB();
        const qf_h16 h0 = qf_i8x16_to_h16(rq0, qf_scale128(rd0));
        const qf_h16 h1 = qf_i8x16_to_h16(rq1, qf_scale128(rd1));
        p23_gul128_lds.x[bf ^ 1u][pj][(hf * 2u + 0u) ^ pj7] = p22_lo8(h0);
        p23_gul128_lds.x[bf ^ 1u][pj][(hf * 2u + 1u) ^ pj7] = p22_hi8(h0);
        p23_gul128_lds.x[bf ^ 1u][pj][(4u + hf * 2u + 0u) ^ pj7] = p22_lo8(h1);
        p23_gul128_lds.x[bf ^ 1u][pj][(4u + hf * 2u + 1u) ^ pj7] = p22_hi8(h1);
        lbarrier();
        bf ^= 1u;
      }
    }
  } else {
    for (u32 kb0 = 0u; kb0 < nb; kb0 += 2u) {
      const int more = (kb0 + 2u < nb);
      P23_WAIT_W(wq0, wq1, wq2, wq3, ws0, ws1);
      P23_SB();
      u32x4 rq0 = (u32x4)(0u), rq1 = (u32x4)(0u);
      float rd0 = 0.0f, rd1 = 0.0f;
      if (more) {
        xq_off += 64u; xd_off += 8u;
        rq0 = *(const G u32x4 *)(X + xq_off);
        rq1 = *(const G u32x4 *)(X + xq_off + 32u);
        rd0 = *(const G float *)(xd_b + xd_off);
        rd1 = *(const G float *)(xd_b + xd_off + 4u);
      }
      P23_SB();
      {
        const f16 wdk0 = ws0 * (f16)128.0f, wdk1 = ws1 * (f16)128.0f;
        u32 ck = lane() & 15u; __asm__ volatile("" : "+v"(ck));
        const u32 c7 = ck & 7u;
#define P23G_W4(BW_, KH_) do { \
          const qf_h16 _bw = (BW_); \
          const LDSP p22_h8 *_xlo = &p23_gul128_lds.x[bf][ck][((KH_) * 2u + 0u) ^ c7]; \
          const LDSP p22_h8 *_xhi = &p23_gul128_lds.x[bf][ck][((KH_) * 2u + 1u) ^ c7]; \
          qf_h16 _a0 = P23G_LD(0u), _a1 = P23G_LD(128u); P23_SB(); \
          acc0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(_a0, _bw, acc0); _a0 = P23G_LD(256u); P23_SB(); \
          acc1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(_a1, _bw, acc1); _a1 = P23G_LD(384u); P23_SB(); \
          acc2 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(_a0, _bw, acc2); P23_SB(); \
          acc3 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(_a1, _bw, acc3); P23_SB(); \
        } while (0)
        P23G_W4(qf_i8x16_to_h16(wq0, wdk0), 0u);
        P23G_W4(qf_i8x16_to_h16(wq1, wdk0), 1u);
        P23G_W4(qf_i8x16_to_h16(wq2, wdk1), 2u);
        P23G_W4(qf_i8x16_to_h16(wq3, wdk1), 3u);
#undef P23G_W4
#undef P23G_LD
      }
      P23_SB();
      if (more) {
        P23_WAIT_X(rq0, rq1, rd0, rd1);
        P23_SB();
        w_off += w_step; s_off += s_step;
        const G u32x4 *p0w = (const G u32x4 *)(qw + w_off);
        const G u32x4 *p1w = (const G u32x4 *)(qw + (u32)(w_off + wst));
        wq0 = p0w[0]; wq1 = p0w[1]; wq2 = p1w[0]; wq3 = p1w[1];
        ws0 = *(const G f16 *)(qs + s_off); ws1 = *(const G f16 *)(qs + (u32)(s_off + sst));
        P23_SB();
        const qf_h16 h0 = qf_i8x16_to_h16(rq0, qf_scale128(rd0));
        const qf_h16 h1 = qf_i8x16_to_h16(rq1, qf_scale128(rd1));
        p23_gul128_lds.x[bf ^ 1u][pj][(hf * 2u + 0u) ^ pj7] = p22_lo8(h0);
        p23_gul128_lds.x[bf ^ 1u][pj][(hf * 2u + 1u) ^ pj7] = p22_hi8(h0);
        p23_gul128_lds.x[bf ^ 1u][pj][(4u + hf * 2u + 0u) ^ pj7] = p22_lo8(h1);
        p23_gul128_lds.x[bf ^ 1u][pj][(4u + hf * 2u + 1u) ^ pj7] = p22_hi8(h1);
        lbarrier();
        bf ^= 1u;
      }
    }
  }

  const u32 l_ep = lane(), h_ep = l_ep >> 4u, c_ep = l_ep & 15u;
  const u32 blk = w & 1u, wtok = w >> 1u, b_idx = (rb >> 5u) + blk, nb_eff = eff >> 5u;
#define P23G_EP(HP_, A0_, A1_) do { \
    const u32 _h0 = (HP_) * 32u; \
    if (_h0 < npp) { \
      const u32 _nh = npp - _h0 < 32u ? npp - _h0 : 32u; \
      lbarrier(); \
      _Pragma("unroll") for (u32 _v = 0u; _v < 8u; _v++) { \
        const u32 _p0 = 2u * _v + h_ep, _p1 = 16u + _p0; \
        if (_p0 < _nh) p23_gul128_lds.y[_p0][16u * w + c_ep] = (A0_)[_v]; \
        if (_p1 < _nh) p23_gul128_lds.y[_p1][16u * w + c_ep] = (A1_)[_v]; \
      } \
      lbarrier(); \
      for (u32 _pj = wtok; _pj < _nh; _pj += 4u) { \
        const u32 _pid = list[pb + _h0 + _pj]; \
        const float _g = p23_gul128_lds.y[_pj][32u * blk + l_ep]; \
        const float _u = p23_gul128_lds.y[_pj][64u + 32u * blk + l_ep]; \
        const float _v = _g / (1.0f + __builtin_expf(-_g)) * _u; \
        quant_wave(_v, b_idx, MQ + (unsigned long)_pid * qstr, nb_eff); \
      } \
    } \
  } while (0)
  P23G_EP(0u, acc0, acc1); P23G_EP(1u, acc2, acc3); P23G_EP(2u, acc4, acc5); P23G_EP(3u, acc6, acc7);
#undef P23G_EP
}

/* 23C: ie_gemm_x8_f16w_wl128_f16m_kb2[_nt] - TP=128 + KB=2 32,768 B 0-bank-conflict LDS
 * + lgkmcnt(4) + zero vmcnt(0) cross-stalls + split uniform do_m4! */
static LDS union {
  p22_h8 x[2u][128u][8u]; /* 32,768 B -> 2 WGs/CU, 0 bank conflicts */
  f16 y[64u][128u];       /* 16,384 B */
} p23_dn128_lds __attribute__((aligned(16)));

static inline __attribute__((always_inline)) void p23_x8_f16w_wl128_kb2_body(
    const G u32 *qw0, const G u16 *qs0, const G u8 *X, G u8 *Y, u32 rows, u32 nb,
    const G u32 *list, const G u32 *offs, const G u32 *tiles, const G u32 *ntiles,
    u32 qwn, u32 qsn, u32 xs, u32 ys, u32 xdiv, u32 kind, const int nt_y) {
  const u32 tid_wl = (u32)P23_RFL(tokid());
  if (tid_wl >= (u32)P23_RFL(ntiles[0])) return;
  const u32 rb = (u32)P23_RFL(wgid()) * 128u;
  if (rb >= rows) return;
  const u32 e = (u32)P23_RFL(tiles[2u * tid_wl] & 0x7FFFFFFFu);
  const u32 pb = (u32)P23_RFL(tiles[2u * tid_wl + 1u]);
  const u32 p1 = (u32)P23_RFL(offs[e + 1u]);
  const u32 npp = p1 - pb < 128u ? p1 - pb : 128u;

  const u32 t0 = tid(), w = (u32)P23_RFL(t0 >> 5u), l = lane(), c = l & 15u;
  const u32 rw = rb + w * 16u;
  const int row_ok = P23_RFL(rw < rows);
  const u32 tiled = (u32)P23_RFL(kind == IE_KIND_Q8T);
  const u32 wst = tiled ? 512u : 32u, sst = tiled ? 32u : 2u;
  const G u8 *qw = (const G u8 *)(qw0 + (unsigned long)e * qwn);
  const G u8 *qs = (const G u8 *)(qs0 + (unsigned long)e * qsn);
  const u32 rr = rw + c < rows ? rw + c : rows - 1u;
  const u32 bi = tiled ? ((rr >> 4u) * nb * 16u + (rr & 15u)) : (rr * nb);
  u32 w_off = bi << 5u, s_off = bi << 1u;

  const u32 pj = t0 >> 1u, hf = t0 & 1u, pj7 = pj & 7u;
  const u32 pid_x = list[pb + (pj < npp ? pj : 0u)];
  const G u8 *xd_b = X + 32u * nb;
  u32 xd_off = (pid_x / xdiv) * xs;
  u32 xq_off = xd_off + hf * 16u;

  u32x4 wq0 = (u32x4)(0u), wq1 = (u32x4)(0u), wq2 = (u32x4)(0u), wq3 = (u32x4)(0u);
  f16 ws0 = (f16)0.0f, ws1 = (f16)0.0f;
  {
    const u32x4 rq0 = *(const G u32x4 *)(X + xq_off), rq1 = *(const G u32x4 *)(X + xq_off + 32u);
    const float rd0 = *(const G float *)(xd_b + xd_off), rd1 = *(const G float *)(xd_b + xd_off + 4u);
    const qf_h16 h0 = qf_i8x16_to_h16(rq0, qf_scale128(rd0));
    const qf_h16 h1 = qf_i8x16_to_h16(rq1, qf_scale128(rd1));
    if (row_ok) {
      const G u32x4 *p0w = (const G u32x4 *)(qw + w_off);
      const G u32x4 *p1w = (const G u32x4 *)(qw + (u32)(w_off + wst));
      wq0 = p0w[0]; wq1 = p0w[1]; wq2 = p1w[0]; wq3 = p1w[1];
      ws0 = *(const G f16 *)(qs + s_off); ws1 = *(const G f16 *)(qs + (u32)(s_off + sst));
    }
    p23_dn128_lds.x[0][pj][(hf * 2u + 0u) ^ pj7] = p22_lo8(h0);
    p23_dn128_lds.x[0][pj][(hf * 2u + 1u) ^ pj7] = p22_hi8(h0);
    p23_dn128_lds.x[0][pj][(4u + hf * 2u + 0u) ^ pj7] = p22_lo8(h1);
    p23_dn128_lds.x[0][pj][(4u + hf * 2u + 1u) ^ pj7] = p22_hi8(h1);
  }
  lbarrier();

  f8 acc0 = (f8)(0.0f), acc1 = (f8)(0.0f), acc2 = (f8)(0.0f), acc3 = (f8)(0.0f);
  f8 acc4 = (f8)(0.0f), acc5 = (f8)(0.0f), acc6 = (f8)(0.0f), acc7 = (f8)(0.0f);
  const int do_m4 = P23_RFL(npp > 64u);
  const u32 w_step = wst << 1u, s_step = sst << 1u;
  /* second weight set: iteration i+1's 2 k-blocks load while iteration i's 32 WMMAs issue */
  u32x4 nq0 = (u32x4)(0u), nq1 = (u32x4)(0u), nq2 = (u32x4)(0u), nq3 = (u32x4)(0u);
  f16 ns0 = (f16)0.0f, ns1 = (f16)0.0f;

  u32 bf = 0u;
  if (do_m4) {
    for (u32 kb0 = 0u; kb0 < nb; kb0 += 2u) {
      const int more = (kb0 + 2u < nb);
      if (row_ok) P23_WAIT_W(wq0, wq1, wq2, wq3, ws0, ws1);
      P23_SB();
      u32x4 rq0 = (u32x4)(0u), rq1 = (u32x4)(0u);
      float rd0 = 0.0f, rd1 = 0.0f;
      if (more) {
        xq_off += 64u; xd_off += 8u;
        rq0 = *(const G u32x4 *)(X + xq_off);
        rq1 = *(const G u32x4 *)(X + xq_off + 32u);
        rd0 = *(const G float *)(xd_b + xd_off);
        rd1 = *(const G float *)(xd_b + xd_off + 4u);
        if (row_ok) { /* weight prefetch: i+1's 2 k-blocks issue now, i's 32 WMMAs hide the latency */
          const u32 nw = w_off + w_step, nsc = s_off + s_step;
          const G u32x4 *q0w = (const G u32x4 *)(qw + nw);
          const G u32x4 *q1w = (const G u32x4 *)(qw + (u32)(nw + wst));
          nq0 = q0w[0]; nq1 = q0w[1]; nq2 = q1w[0]; nq3 = q1w[1];
          ns0 = *(const G f16 *)(qs + nsc); ns1 = *(const G f16 *)(qs + (u32)(nsc + sst));
        }
      }
      P23_SB();
      if (row_ok) {
        const f16 wdk0 = ws0 * (f16)128.0f, wdk1 = ws1 * (f16)128.0f;
        u32 ck = lane() & 15u; __asm__ volatile("" : "+v"(ck));
        const u32 c7 = ck & 7u;
#define P23D_LD(OFF_) p22_cat16(_xlo[(OFF_)], _xhi[(OFF_)])
#define P23D_W8(BW_, KH_) do { \
          const qf_h16 _bw = (BW_); \
          const LDSP p22_h8 *_xlo = &p23_dn128_lds.x[bf][ck][((KH_) * 2u + 0u) ^ c7]; \
          const LDSP p22_h8 *_xhi = &p23_dn128_lds.x[bf][ck][((KH_) * 2u + 1u) ^ c7]; \
          qf_h16 _a0 = P23D_LD(0u), _a1 = P23D_LD(128u); P23_SB(); \
          acc0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(_a0, _bw, acc0); _a0 = P23D_LD(256u); P23_SB(); \
          acc1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(_a1, _bw, acc1); _a1 = P23D_LD(384u); P23_SB(); \
          acc2 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(_a0, _bw, acc2); _a0 = P23D_LD(512u); P23_SB(); \
          acc3 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(_a1, _bw, acc3); _a1 = P23D_LD(640u); P23_SB(); \
          acc4 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(_a0, _bw, acc4); _a0 = P23D_LD(768u); P23_SB(); \
          acc5 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(_a1, _bw, acc5); _a1 = P23D_LD(896u); P23_SB(); \
          acc6 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(_a0, _bw, acc6); P23_SB(); \
          acc7 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(_a1, _bw, acc7); P23_SB(); \
        } while (0)
        P23D_W8(qf_i8x16_to_h16(wq0, wdk0), 0u);
        P23D_W8(qf_i8x16_to_h16(wq1, wdk0), 1u);
        P23D_W8(qf_i8x16_to_h16(wq2, wdk1), 2u);
        P23D_W8(qf_i8x16_to_h16(wq3, wdk1), 3u);
#undef P23D_W8
      }
      P23_SB();
      if (more) {
        P23_WAIT_X(rq0, rq1, rd0, rd1);
        P23_SB();
        w_off += w_step; s_off += s_step;
        wq0 = nq0; wq1 = nq1; wq2 = nq2; wq3 = nq3; ws0 = ns0; ws1 = ns1;
        P23_SB();
        const qf_h16 h0 = qf_i8x16_to_h16(rq0, qf_scale128(rd0));
        const qf_h16 h1 = qf_i8x16_to_h16(rq1, qf_scale128(rd1));
        p23_dn128_lds.x[bf ^ 1u][pj][(hf * 2u + 0u) ^ pj7] = p22_lo8(h0);
        p23_dn128_lds.x[bf ^ 1u][pj][(hf * 2u + 1u) ^ pj7] = p22_hi8(h0);
        p23_dn128_lds.x[bf ^ 1u][pj][(4u + hf * 2u + 0u) ^ pj7] = p22_lo8(h1);
        p23_dn128_lds.x[bf ^ 1u][pj][(4u + hf * 2u + 1u) ^ pj7] = p22_hi8(h1);
        lbarrier();
        bf ^= 1u;
      }
    }
  } else {
    for (u32 kb0 = 0u; kb0 < nb; kb0 += 2u) {
      const int more = (kb0 + 2u < nb);
      if (row_ok) P23_WAIT_W(wq0, wq1, wq2, wq3, ws0, ws1);
      P23_SB();
      u32x4 rq0 = (u32x4)(0u), rq1 = (u32x4)(0u);
      float rd0 = 0.0f, rd1 = 0.0f;
      if (more) {
        xq_off += 64u; xd_off += 8u;
        rq0 = *(const G u32x4 *)(X + xq_off);
        rq1 = *(const G u32x4 *)(X + xq_off + 32u);
        rd0 = *(const G float *)(xd_b + xd_off);
        rd1 = *(const G float *)(xd_b + xd_off + 4u);
        if (row_ok) { /* weight prefetch: i+1's 2 k-blocks issue now, i's 32 WMMAs hide the latency */
          const u32 nw = w_off + w_step, nsc = s_off + s_step;
          const G u32x4 *q0w = (const G u32x4 *)(qw + nw);
          const G u32x4 *q1w = (const G u32x4 *)(qw + (u32)(nw + wst));
          nq0 = q0w[0]; nq1 = q0w[1]; nq2 = q1w[0]; nq3 = q1w[1];
          ns0 = *(const G f16 *)(qs + nsc); ns1 = *(const G f16 *)(qs + (u32)(nsc + sst));
        }
      }
      P23_SB();
      if (row_ok) {
        const f16 wdk0 = ws0 * (f16)128.0f, wdk1 = ws1 * (f16)128.0f;
        u32 ck = lane() & 15u; __asm__ volatile("" : "+v"(ck));
        const u32 c7 = ck & 7u;
#define P23D_W4(BW_, KH_) do { \
          const qf_h16 _bw = (BW_); \
          const LDSP p22_h8 *_xlo = &p23_dn128_lds.x[bf][ck][((KH_) * 2u + 0u) ^ c7]; \
          const LDSP p22_h8 *_xhi = &p23_dn128_lds.x[bf][ck][((KH_) * 2u + 1u) ^ c7]; \
          qf_h16 _a0 = P23D_LD(0u), _a1 = P23D_LD(128u); P23_SB(); \
          acc0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(_a0, _bw, acc0); _a0 = P23D_LD(256u); P23_SB(); \
          acc1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(_a1, _bw, acc1); _a1 = P23D_LD(384u); P23_SB(); \
          acc2 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(_a0, _bw, acc2); P23_SB(); \
          acc3 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(_a1, _bw, acc3); P23_SB(); \
        } while (0)
        P23D_W4(qf_i8x16_to_h16(wq0, wdk0), 0u);
        P23D_W4(qf_i8x16_to_h16(wq1, wdk0), 1u);
        P23D_W4(qf_i8x16_to_h16(wq2, wdk1), 2u);
        P23D_W4(qf_i8x16_to_h16(wq3, wdk1), 3u);
#undef P23D_W4
#undef P23D_LD
      }
      P23_SB();
      if (more) {
        P23_WAIT_X(rq0, rq1, rd0, rd1);
        P23_SB();
        w_off += w_step; s_off += s_step;
        wq0 = nq0; wq1 = nq1; wq2 = nq2; wq3 = nq3; ws0 = ns0; ws1 = ns1;
        P23_SB();
        const qf_h16 h0 = qf_i8x16_to_h16(rq0, qf_scale128(rd0));
        const qf_h16 h1 = qf_i8x16_to_h16(rq1, qf_scale128(rd1));
        p23_dn128_lds.x[bf ^ 1u][pj][(hf * 2u + 0u) ^ pj7] = p22_lo8(h0);
        p23_dn128_lds.x[bf ^ 1u][pj][(hf * 2u + 1u) ^ pj7] = p22_hi8(h0);
        p23_dn128_lds.x[bf ^ 1u][pj][(4u + hf * 2u + 0u) ^ pj7] = p22_lo8(h1);
        p23_dn128_lds.x[bf ^ 1u][pj][(4u + hf * 2u + 1u) ^ pj7] = p22_hi8(h1);
        lbarrier();
        bf ^= 1u;
      }
    }
  }

  const u32 l_ep = lane(), h_ep = l_ep >> 4u, c_ep = l_ep & 15u;
  const u32 c4 = l_ep * 4u, r_out4 = rb + c4;
#define P23D_EP(HP_, A0_, A1_, A2_, A3_) do { \
    const u32 _h0 = (HP_) * 64u; \
    if (_h0 < npp) { \
      const u32 _nh = npp - _h0 < 64u ? npp - _h0 : 64u; \
      lbarrier(); \
      _Pragma("unroll") for (u32 _v = 0u; _v < 8u; _v++) { \
        const u32 _p0 = 2u * _v + h_ep, _p1 = 16u + _p0, _p2 = 32u + _p0, _p3 = 48u + _p0; \
        if (_p0 < _nh) p23_dn128_lds.y[_p0][16u * w + c_ep] = (f16)__builtin_fminf(__builtin_fmaxf((A0_)[_v], -65504.0f), 65504.0f); \
        if (_p1 < _nh) p23_dn128_lds.y[_p1][16u * w + c_ep] = (f16)__builtin_fminf(__builtin_fmaxf((A1_)[_v], -65504.0f), 65504.0f); \
        if (_p2 < _nh) p23_dn128_lds.y[_p2][16u * w + c_ep] = (f16)__builtin_fminf(__builtin_fmaxf((A2_)[_v], -65504.0f), 65504.0f); \
        if (_p3 < _nh) p23_dn128_lds.y[_p3][16u * w + c_ep] = (f16)__builtin_fminf(__builtin_fmaxf((A3_)[_v], -65504.0f), 65504.0f); \
      } \
      lbarrier(); \
      if (r_out4 < rows) { \
        for (u32 _pj = w; _pj < _nh; _pj += 8u) { \
          const u32 _pid = list[pb + _h0 + _pj]; \
          G dwf17_h4 *_dst = (G dwf17_h4 *)((G f16 *)(Y + (unsigned long)_pid * ys) + r_out4); \
          const dwf17_h4 _v4 = *(const LDSP dwf17_h4 *)&p23_dn128_lds.y[_pj][c4]; \
          if (nt_y) __builtin_nontemporal_store(_v4, _dst); \
          else *_dst = _v4; \
        } \
      } \
    } \
  } while (0)
  P23D_EP(0u, acc0, acc1, acc2, acc3); P23D_EP(1u, acc4, acc5, acc6, acc7);
#undef P23D_EP
}
KERNEL ie_gemm_x8_f16w_wl128_f16m_kb2(const G u32 *qw0, const G u16 *qs0, const G u8 *X, G u8 *Y, u32 rows, u32 nb,
                                      const G u32 *list, const G u32 *offs, const G u32 *tiles, const G u32 *ntiles,
                                      u32 qwn, u32 qsn, u32 xs, u32 ys, u32 xdiv, u32 kind) {
  p23_x8_f16w_wl128_kb2_body(qw0, qs0, X, Y, rows, nb, list, offs, tiles, ntiles, qwn, qsn, xs, ys, xdiv, kind, 0);
}
KERNEL ie_gemm_x8_f16w_wl128_f16m_kb2_nt(const G u32 *qw0, const G u16 *qs0, const G u8 *X, G u8 *Y, u32 rows, u32 nb,
                                         const G u32 *list, const G u32 *offs, const G u32 *tiles, const G u32 *ntiles,
                                         u32 qwn, u32 qsn, u32 xs, u32 ys, u32 xdiv, u32 kind) {
  p23_x8_f16w_wl128_kb2_body(qw0, qs0, X, Y, rows, nb, list, offs, tiles, ntiles, qwn, qsn, xs, ys, xdiv, kind, 1);
}
#endif
