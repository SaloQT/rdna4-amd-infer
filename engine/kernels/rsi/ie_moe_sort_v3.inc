/* ie_moe_sort_v3 (RSI T2): stable counting sort of the pairs by expert for
 * K=8, n_exp<=256, T<=8192 -- bitwise-identical output to ie_moe_sort.
 * Same redundant-count structure as ie_moe_sort_v2 (every workgroup counts
 * all pairs and takes the exclusive prefix; workgroup 0 writes offs; each
 * workgroup scatters only its own experts via its token bitmap), but the
 * counts go to wave-private LDS copies (8 waves x 256 experts, stride 264
 * to spread LDS banks): the T*8 atomic adds then contend only within one
 * wave64 instead of across all 256 threads, and the copies are merged with
 * 8 plain loads per thread before the wave prefix. Grid is chosen by the
 * launcher (32 workgroups in the RSI eval). */
static LDS u32 ms3_cnt[8][264];
static LDS u32 ms3_bm[2048];
static LDS u32 ms3_bm2[256];
static LDS u32 ms3_dup, ms3_wt[8];

KERNEL ie_moe_sort_v3(const G u32 *route, u32 rst, u32 T, u32 K, u32 n_exp, G u32 *offs, G u32 *list) {
  (void)K;
  const u32 t = tid(), l = lane(), w = t >> 5, nw = (T + 31u) >> 5, g = wgid(), ng = ngroups_x();
  const u32 epg = (n_exp + ng - 1u) / ng, e0 = g * epg < n_exp ? g * epg : n_exp;
  const u32 ne = n_exp - e0 < epg ? n_exp - e0 : epg;
  const int bm = ne * nw <= 2048u;
  const u32 wbase = w * 264u;
  for (u32 i = t; i < 8u * 264u; i += NT) ms3_cnt[0][i] = 0u;
  if (bm)
    for (u32 i = t; i < ne * nw; i += NT) ms3_bm[i] = 0u;
  if (t == 0u) ms3_dup = 0u;
  lbarrier();
  for (u32 tk = t; tk < T; tk += NT) {
    const G u32 *rr = (const G u32 *)((const G u8 *)route + (unsigned long)tk * rst);
    const u32x4 a = *(const G u32x4 *)rr, b = *(const G u32x4 *)(rr + 4u);
    const u32 es[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
    const u32 tw = tk >> 5, m = 1u << (tk & 31u);
#pragma unroll
    for (u32 k = 0u; k < 8u; k++) {
      const u32 e = es[k];
      __atomic_fetch_add(&ms3_cnt[0][wbase + e], 1u, __ATOMIC_RELAXED);
      if (bm && e - e0 < ne) {
        if (__atomic_fetch_or(&ms3_bm[(e - e0) * nw + tw], m, __ATOMIC_RELAXED) & m) ms3_dup = 1u;
      }
    }
  }
  lbarrier();
  if (t < n_exp) {
    u32 s = 0u;
#pragma unroll
    for (u32 q = 0u; q < 8u; q++) s += ms3_cnt[0][q * 264u + t];
    ms3_bm2[t] = s;
  }
  lbarrier();
  const u32 v = t < n_exp ? ms3_bm2[t] : 0u;
  u32 tot;
  const u32 pre = ms_wave_pre(v, l, &tot);
  if (l == 0u) ms3_wt[w] = tot;
  lbarrier();
  u32 add = 0u, all = 0u;
#pragma unroll
  for (u32 q = 0u; q < 8u; q++) add += q < w ? ms3_wt[q] : 0u, all += ms3_wt[q];
  if (t < n_exp) {
    ms3_bm2[t] = add + pre;
    if (g == 0u) offs[t] = add + pre;
  }
  if (t == 0u && g == 0u) offs[n_exp] = all;
  lbarrier();
  if (!bm || ms3_dup) {
    if (t == 0u) {
      for (u32 tk = 0u; tk < T; tk++) {
        const G u32 *rr = (const G u32 *)((const G u8 *)route + (unsigned long)tk * rst);
        const u32x4 a = *(const G u32x4 *)rr, b = *(const G u32x4 *)(rr + 4u);
        const u32 es[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
        for (u32 k = 0u; k < 8u; k++) {
          const u32 e = es[k];
          if (e - e0 < ne) list[ms3_bm2[e]++] = tk * 8u + k;
        }
      }
    }
    return;
  }
  for (u32 i = w; i < ne; i += 8u) {
    const u32 e = e0 + i;
    u32 base = ms3_bm2[e];
    for (u32 c = 0u; c < nw; c += 32u) {
      const u32 wi = c + l, wd = wi < nw ? ms3_bm[i * nw + wi] : 0u;
      u32 wtot;
      u32 d = base + ms_wave_pre((u32)__builtin_popcount(wd), l, &wtot);
      for (u32 mm = wd; mm; mm &= mm - 1u) {
        const u32 tk = 32u * wi + (u32)__builtin_ctz(mm);
        const G u32 *rr = (const G u32 *)((const G u8 *)route + (unsigned long)tk * rst);
        const u32x4 a = *(const G u32x4 *)rr, b = *(const G u32x4 *)(rr + 4u);
        const u32 c8[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
        u32 k = 0u;
#pragma unroll
        for (u32 q = 1u; q < 8u; q++) k = c8[q] == e ? q : k;
        list[d++] = tk * 8u + k;
      }
      base += wtot;
    }
  }
}
