/* RSI T2: head-packed variant of ie_df_qkv_v2_f16.
 * Baseline grid is (nh+2*nkv, (T+7)/8) with one wave per token (7 of 8 waves
 * idle when T<8, e.g. df_ctx per-token ingest). Here each wave owns one
 * (head, token) pair: grid ((nh+2*nkv+7)/8, T). Same lane->element mapping,
 * same ss summation order (tp3_wave_sum_all) and same RoPE math per wave as
 * ie_df_qkv_v2_f16, so results are bit-exact; only the wave assignment and
 * the workgroup count change. Norm-weight loads are hoisted above the
 * ss/reduction chain (pure scheduling, values unchanged). */
KERNEL ie_df_qkv_v2_f16_hp(G float *x, u32 xs, const G float *qw, const G float *kw, G f16 *kc, G f16 *vc,
                           float log2_step, u32 nh, u32 nkv, u32 pos, float eps, u32 ring, u32 T) {
  const u32 h = wgid() * 8u + (tid() >> 5);
  const u32 tok = tokid();
  if (tok >= T || h >= nh + 2u * nkv) return;
  const u32 l = lane();
  const u32 kvd = nkv * 128u, p = pos + tok, row = p % ring;
  G float *xt = x + (unsigned long)tok * xs;
  if (h >= nh + nkv) {
    const u32 kh = h - nh - nkv;
    const G float *src = xt + (unsigned long)(nh * 128u + kvd + kh * 128u);
    const tp1_f2 v0 = *(const G tp1_f2 *)(src + 2u * l);
    const tp1_f2 v1 = *(const G tp1_f2 *)(src + 64u + 2u * l);
    G f16 *dst = vc + (unsigned long)row * kvd + (unsigned long)kh * 128u;
    *(G dfwf_h2 *)(dst + 2u * l) = (dfwf_h2){(f16)v0.x, (f16)v0.y};
    *(G dfwf_h2 *)(dst + 64u + 2u * l) = (dfwf_h2){(f16)v1.x, (f16)v1.y};
    return;
  }
  G float *v = xt + (unsigned long)h * 128u;
  const tp1_f2 xv0 = *(const G tp1_f2 *)(v + 2u * l);
  const tp1_f2 xv1 = *(const G tp1_f2 *)(v + 64u + 2u * l);
  const float x00 = xv0.x, x01 = xv0.y, x10 = xv1.x, x11 = xv1.y;
  const G float *wt = h < nh ? qw : kw;
  const tp1_f2 wv0 = *(const G tp1_f2 *)(wt + 2u * l);
  const tp1_f2 wv1 = *(const G tp1_f2 *)(wt + 64u + 2u * l);
  float ss = x00 * x00 + x01 * x01 + x10 * x10 + x11 * x11;
  ss = tp3_wave_sum_all(ss);
  const float r = tp1_rsqf_nr(ss * (1.0f / 128.0f) + eps);
  const float y00 = (x00 * r) * wv0.x, y01 = (x01 * r) * wv0.y;
  const float y10 = (x10 * r) * wv1.x, y11 = (x11 * r) * wv1.y;
  const float pf = (float)p;
  const float inv0 = tp3_exp2f_hw((float)(2u * l) * log2_step);
  const float inv1 = tp3_exp2f_hw((float)(2u * l + 1u) * log2_step);
  const float th0 = pf * inv0;
  const float k0 = __builtin_rintf(th0 * 0.15915494309189535f);
  const float rev0 = (__builtin_fmaf(k0, -6.283203125f, th0) + k0 * 1.781782041366e-5f) * 0.15915494309189535f;
  const float th1 = pf * inv1;
  const float k1 = __builtin_rintf(th1 * 0.15915494309189535f);
  const float rev1 = (__builtin_fmaf(k1, -6.283203125f, th1) + k1 * 1.781782041366e-5f) * 0.15915494309189535f;
  float s0, c0, s1, c1;
  tp3_sincos_rev(rev0, &s0, &c0);
  tp3_sincos_rev(rev1, &s1, &c1);
  const tp1_f2 o0 = {y00 * c0 - y10 * s0, y01 * c1 - y11 * s1};
  const tp1_f2 o1 = {y10 * c0 + y00 * s0, y11 * c1 + y01 * s1};
  if (h < nh) {
    *(G tp1_f2 *)(v + 2u * l) = o0;
    *(G tp1_f2 *)(v + 64u + 2u * l) = o1;
  } else {
    G f16 *dst = kc + (unsigned long)row * kvd + (unsigned long)(h - nh) * 128u;
    *(G dfwf_h2 *)(dst + 2u * l) = (dfwf_h2){(f16)o0.x, (f16)o0.y};
    *(G dfwf_h2 *)(dst + 64u + 2u * l) = (dfwf_h2){(f16)o1.x, (f16)o1.y};
  }
}
