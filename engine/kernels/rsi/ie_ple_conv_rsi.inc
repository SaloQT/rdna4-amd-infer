/* RSI T2: ie_ple_conv_rsi -- f32x4 PLE dilated causal depthwise conv1d (kern=4)
 * with (channel-tile x token-tile) parallelism. Same argument list as the
 * baseline ie_ple_conv.
 *
 * Baseline ie_ple_conv is one channel per thread on a 1-D grid ((n+255)/256, 1):
 * for n=8192 that is 32 workgroups and every thread serially walks all T tokens
 * (prefill4k trace: 1 launch, 2822 us, cu_util 0.2 -- CU-TAIL-STARVED).
 *
 * This kernel keeps the exact scalar history semantics
 *   b[t] = res[t] + c[t] + silu(sum_k w[k] * a[t - (3-k)*dil])
 * (history before the chunk comes from the 32-row ring, exactly as ie_ple_conv)
 * but maps 4 consecutive channels per thread (f32x4 loads/stores) and splits
 * the token range into 64-token tiles on grid y, so a 4096-token prefill
 * launches (n/4/256) * (4096/64) = 512 workgroups instead of 32.
 * For dil=3 the three history taps become shift registers (1 load of `a`
 * per token instead of 4); other dilations take the generic history-load path.
 * SiLU is the scalar kernel's exact expf/div form (bit-exact output); the
 * a/c/res loads and b store are nontemporal (single-use streams).
 * Grid: ((n/4 + 255)/256, ceil(T/64), 0), block 256. Requires n, as, cs, rs, bs
 * multiples of 4 and 16B-aligned base pointers (host checks).
 *
 * Ring update: the host launches ie_ple_ring_store after this kernel when
 * T > 32 (as for ie_ple_conv_v2); for T <= 32 (single tile) the ring rows are
 * written here at the end. gridZ == 1 is a measurement mode (never used by the
 * host, which launches gz=1): those tiles skip the compute and only write the
 * ring rows of their own last-window tokens, which makes a lone gz=2 launch
 * output-identical to ie_ple_conv for kbench replay -- the host-side
 * ring_store then re-writes the same values.
 * Tile 0 preloads its ring history before any later tile can dispatch its
 * final ring writes (workgroups dispatch in linear order), so the reads
 * cannot observe them. */

static inline __attribute__((always_inline)) float ple_rsi_silu(float x) { return x / (1.0f + __builtin_expf(-x)); }

static inline __attribute__((always_inline)) u32 ple_rsi_phase(const G float *a, const G float *c, const G float *res,
                                                               G float *b, u32 as, u32 cs, u32 rs, u32 bs, u32 ch4,
                                                               u32 t, u32 t_end, f32x4 w0, f32x4 w1, f32x4 w2, f32x4 w3,
                                                               f32x4 *h0, f32x4 *h1, f32x4 *h2) {
  if (t >= t_end) return t;
  const f32x4 cur = __builtin_nontemporal_load((const G f32x4 *)(a + (unsigned long)t * as + ch4));
  const f32x4 acc = w0 * (*h0) + w1 * (*h1) + w2 * (*h2) + w3 * cur;
  const f32x4 cv = {ple_rsi_silu(acc.x), ple_rsi_silu(acc.y), ple_rsi_silu(acc.z), ple_rsi_silu(acc.w)};
  __builtin_nontemporal_store(
      __builtin_nontemporal_load((const G f32x4 *)(res + (unsigned long)t * rs + ch4)) + __builtin_nontemporal_load((const G f32x4 *)(c + (unsigned long)t * cs + ch4)) + cv,
      (G f32x4 *)(b + (unsigned long)t * bs + ch4));
  *h0 = *h1;
  *h1 = *h2;
  *h2 = cur;
  return t + 1u;
}

KERNEL ie_ple_conv_rsi(const G float *a, const G float *c, const G float *res, const G float *w, G float *ring, G float *b,
                       u32 n, u32 dil, u32 pos, u32 T, u32 as, u32 cs, u32 rs, u32 bs) {
  const u32 ch4 = (wgid() * NT + tid()) * 4u;
  if (ch4 >= n) return;
  const u32 t_tile = 64u;
  const u32 t_start = tokid() * t_tile;
  if (t_start >= T) return;
  const u32 t_end = t_start + t_tile < T ? t_start + t_tile : T;
  const u32 zmode = __builtin_amdgcn_workgroup_id_z();
  if (zmode == 1u) {
    const u32 t0 = T > 32u ? T - 32u : 0u;
    if (t_end > t0)
      for (u32 t = t_start > t0 ? t_start : t0; t < t_end; t++)
        *(G f32x4 *)(ring + (unsigned long)((pos + t) & 31u) * n + ch4) =
            *(const G f32x4 *)(a + (unsigned long)t * as + ch4);
    return;
  }
  if (zmode > 1u) return;
  const f32x4 raw0 = *(const G f32x4 *)(w + ch4 * 4u + 0u);
  const f32x4 raw1 = *(const G f32x4 *)(w + ch4 * 4u + 4u);
  const f32x4 raw2 = *(const G f32x4 *)(w + ch4 * 4u + 8u);
  const f32x4 raw3 = *(const G f32x4 *)(w + ch4 * 4u + 12u);
  const f32x4 w0 = {raw0.x, raw1.x, raw2.x, raw3.x};
  const f32x4 w1 = {raw0.y, raw1.y, raw2.y, raw3.y};
  const f32x4 w2 = {raw0.z, raw1.z, raw2.z, raw3.z};
  const f32x4 w3 = {raw0.w, raw1.w, raw2.w, raw3.w};
  if (dil == 3u && t_end - t_start >= 4u) {
    const long long ts0 = (long long)t_start;
    f32x4 h0_0 = tp1_ple_ld(a, ring, pos, as, n, ch4, ts0 - 9);
    f32x4 h0_1 = tp1_ple_ld(a, ring, pos, as, n, ch4, ts0 - 6);
    f32x4 h0_2 = tp1_ple_ld(a, ring, pos, as, n, ch4, ts0 - 3);
    f32x4 h1_0 = tp1_ple_ld(a, ring, pos, as, n, ch4, ts0 - 8);
    f32x4 h1_1 = tp1_ple_ld(a, ring, pos, as, n, ch4, ts0 - 5);
    f32x4 h1_2 = tp1_ple_ld(a, ring, pos, as, n, ch4, ts0 - 2);
    f32x4 h2_0 = tp1_ple_ld(a, ring, pos, as, n, ch4, ts0 - 7);
    f32x4 h2_1 = tp1_ple_ld(a, ring, pos, as, n, ch4, ts0 - 4);
    f32x4 h2_2 = tp1_ple_ld(a, ring, pos, as, n, ch4, ts0 - 1);
    for (u32 t = t_start; t < t_end;) {
      t = ple_rsi_phase(a, c, res, b, as, cs, rs, bs, ch4, t, t_end, w0, w1, w2, w3, &h0_0, &h0_1, &h0_2);
      t = ple_rsi_phase(a, c, res, b, as, cs, rs, bs, ch4, t, t_end, w0, w1, w2, w3, &h1_0, &h1_1, &h1_2);
      t = ple_rsi_phase(a, c, res, b, as, cs, rs, bs, ch4, t, t_end, w0, w1, w2, w3, &h2_0, &h2_1, &h2_2);
    }
  } else {
    for (u32 t = t_start; t < t_end; t++) {
      const long long tl = (long long)t;
      const f32x4 x0 = tp1_ple_ld(a, ring, pos, as, n, ch4, tl - (long long)(3u * dil));
      const f32x4 x1 = tp1_ple_ld(a, ring, pos, as, n, ch4, tl - (long long)(2u * dil));
      const f32x4 x2 = tp1_ple_ld(a, ring, pos, as, n, ch4, tl - (long long)dil);
      const f32x4 x3 = __builtin_nontemporal_load((const G f32x4 *)(a + (unsigned long)t * as + ch4));
      const f32x4 acc = w0 * x0 + w1 * x1 + w2 * x2 + w3 * x3;
      const f32x4 cv = {ple_rsi_silu(acc.x), ple_rsi_silu(acc.y), ple_rsi_silu(acc.z), ple_rsi_silu(acc.w)};
      __builtin_nontemporal_store(
          __builtin_nontemporal_load((const G f32x4 *)(res + (unsigned long)t * rs + ch4)) + __builtin_nontemporal_load((const G f32x4 *)(c + (unsigned long)t * cs + ch4)) + cv,
          (G f32x4 *)(b + (unsigned long)t * bs + ch4));
    }
  }
  const u32 t0 = T > 32u ? T - 32u : 0u;
  if (T <= 32u && t_start == 0u && t_end > t0) {
    for (u32 t = t_start > t0 ? t_start : t0; t < t_end; t++)
      *(G f32x4 *)(ring + (unsigned long)((pos + t) & 31u) * n + ch4) =
          *(const G f32x4 *)(a + (unsigned long)t * as + ch4);
  }
}
