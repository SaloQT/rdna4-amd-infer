/* 1-Launch Persistent Fused HC Mixer for verify T=2..16 (adapted from gufo-org/gufo, MIT):
 * Fuses ALL 6 ops (HC_COMBINE + GRMSNORM + W_down GEMV + HC_SILU + W_up GEMV + HC_MIX [+ tap COPY])
 * into ONE 68-WG launch (18,448 B union LDS, w=16 -> 80 concurrent WGs >> 68 -> deadlock-free),
 * with overlapped W_up DRAM prefetch behind W_down tail + split-K reduction.
 * 100% 0-ULP bit-exact vs ie_hc_norm_down_xt8/16 + ie_hc_upmix_rn_t8/16_v2.
 */
#if defined(__GFX11__) && !defined(IE_MEGA)

typedef union {
  struct {
    u32x4 a0[8][64];
    u32x4 a1[8][64];
    float da[8][64];
  } dn; /* 18,432 B */
  struct {
    u8 q[16 * URN_QS];
    float d[8 * 16];
  } up_s; /* 4,864 B */
  float up_y[16][128]; /* 8,192 B */
} hcf_lds_t;
static LDS hcf_lds_t hcf_u __attribute__((aligned(16)));

KERNEL ie_hc_fused_xt8(const G float *a, const G float *c, const G float *inj, float escale, G float *res_next,
                       const G float *nw, G float *xn, G u8 *xq, float eps,
                       u32 as, u32 cs, u32 is, u32 rns, u32 xns, u32 qs_str,
                       const G u32 *qw, const G f16 *qs, G float *y, u32 rows, u32 nb, u32 ys, u32 T,
                       G float *part, G u32 *cnt,
                       float sescale, const G u32 *up_qw, const G f16 *up_qs,
                       G float *out, u32 bs, G u8 *qo, u32 qstr, u32 n, float mescale) {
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
    if (l == 0u) hcf_u.dn.da[0][wv] = ss;
    lbarrier();
    const float tot = ((hcf_u.dn.da[0][0] + hcf_u.dn.da[0][1]) + (hcf_u.dn.da[0][2] + hcf_u.dn.da[0][3]))
                    + ((hcf_u.dn.da[0][4] + hcf_u.dn.da[0][5]) + (hcf_u.dn.da[0][6] + hcf_u.dn.da[0][7]));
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

  if (wv < T) {
    const G u8 *xt = xq + (unsigned long)wv * qs_str;
    const G u32 *aw = (const G u32 *)xt;
    const G float *da = (const G float *)(xt + 32u * nb);
    const u32 i0 = b_base + l, i1 = b_base + 32u + l;
    hcf_u.dn.a0[wv][l] = *(const G u32x4 *)(aw + i0 * 8u);
    hcf_u.dn.a1[wv][l] = *(const G u32x4 *)(aw + i0 * 8u + 4u);
    hcf_u.dn.da[wv][l] = da[i0];
    hcf_u.dn.a0[wv][l + 32u] = *(const G u32x4 *)(aw + i1 * 8u);
    hcf_u.dn.a1[wv][l + 32u] = *(const G u32x4 *)(aw + i1 * 8u + 4u);
    hcf_u.dn.da[wv][l + 32u] = da[i1];
  }
  lbarrier();

  if (has0) {
#pragma clang fp contract(off)
    const float m0a = (float)s0ha, m1a = (float)s1ha, m0b = (float)s0hb, m1b = (float)s1hb;
    const unsigned long pbase = ((unsigned long)rg * ks + kidx) * 128ul + (unsigned long)(wv * 2u);
#pragma clang loop unroll(disable)
    for (u32 t = 0u; t < T; t++) {
      const u32x4 a0 = hcf_u.dn.a0[t][l], a1 = hcf_u.dn.a1[t][l];
      const u32x4 b0v = hcf_u.dn.a0[t][l + 32u], b1v = hcf_u.dn.a1[t][l + 32u];
      const float d_0 = hcf_u.dn.da[t][l], d_1 = hcf_u.dn.da[t][l + 32u];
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
  if (moe_arrive(&cnt[2u + rg], ks)) {
    if (t0 < 128u) {
      const u32 t = t0 >> 4, rm = t0 & 15u, r = rg * 16u + rm;
      if (t < T && r < rows) {
        const unsigned long rbase = (unsigned long)rg * ks * 128ul + (unsigned long)t * 16ul + rm;
        float sum = 0.0f;
        for (u32 s = 0u; s < ks; s++) sum += part[rbase + (unsigned long)s * 128ul];
        y[(unsigned long)t * ys + r] = sum;
      }
    }
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
    barrier();
    if (t0 == 0u) __scoped_atomic_fetch_add(&cnt[20], 1u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
  }

  /* Overlapped W_up DRAM prefetch BEFORE polling cnt[20] == 17 */
  const u32 d0 = wg * 32u;
  const u32 h = l >> 4, c_up = l & 15u;
  const u32 rw = (wv >> 1) * n + d0 + (wv & 1u) * 16u;
  const G u32x4 *wp = (const G u32x4 *)((const G u8 *)up_qw + (unsigned long)(rw + c_up) * 8u * 32u);
  const G f16 *srow = up_qs + (unsigned long)(rw + c_up) * 8u;
  urn_h4 sh0 = (urn_h4)((f16)0.0f), sh1 = (urn_h4)((f16)0.0f);
  x8_v4i w0b[2], w1b[2];
  if (wg < 64u) {
    sh0 = *(const G urn_h4 *)srow;
    sh1 = *(const G urn_h4 *)(srow + 4u);
    w0b[0] = __builtin_bit_cast(x8_v4i, wp[0]);
    w1b[0] = __builtin_bit_cast(x8_v4i, wp[1]);
    w0b[1] = __builtin_bit_cast(x8_v4i, wp[2]);
    w1b[1] = __builtin_bit_cast(x8_v4i, wp[3]);
  }
  __builtin_amdgcn_sched_barrier(0);

  if (t0 == 0u) {
    while (__scoped_atomic_load_n(&cnt[20], __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE) < 17u)
      __builtin_amdgcn_s_sleep(1);
    if (__scoped_atomic_fetch_add(&cnt[21], 1u, __ATOMIC_ACQ_REL, __MEMORY_SCOPE_DEVICE) == 67u) {
      __scoped_atomic_store_n(&cnt[20], 0u, __ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
      __scoped_atomic_store_n(&cnt[21], 0u, __ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
    }
  }
  barrier();
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
  if (wg >= 64u) return;

  const u32 los = ys * 4u;
  const u32 ntb = T * 8u;
#pragma clang loop unroll(disable)
  for (u32 tb = wv; tb < ntb; tb += 8u) {
    const u32 tok = tb >> 3, blk = tb & 7u;
    const G float *lt = (const G float *)((const G u8 *)y + (unsigned long)tok * los);
    const float v = lt[blk * 32u + l] * sescale;
    const float yv = v * urn_fast_sigmoid(v);
    const float amax = wave_max_pos(__builtin_fabsf(yv));
    const float d = amax * (1.0f / 127.0f);
    const float inv_d = amax != 0.0f ? (127.0f * hcsh_rcp_nr_x8(amax)) : 0.0f;
    int qi = (int)__builtin_rintf(yv * inv_d);
    qi = qi > 127 ? 127 : (qi < -127 ? -127 : qi);
    const u32 pack4 = hcsh_pack4_i8_x8(qi);
    LDSP u8 *qp = hcf_u.up_s.q + tok * URN_QS;
    if ((l & 3u) == 0u) *(LDSP u32 *)(qp + blk * 32u + l) = pack4;
    if (l == 0u) hcf_u.up_s.d[blk * 16u + ((tok & 1u) * 8u + (tok >> 1))] = d;
  }
  lbarrier();

  const f32x4 wd0 = __builtin_convertvector(sh0, f32x4);
  const f32x4 wd1 = __builtin_convertvector(sh1, f32x4);
  const float wda[8] = {wd0.x, wd0.y, wd0.z, wd0.w, wd1.x, wd1.y, wd1.z, wd1.w};
  v8i x8z = (v8i)(0);
  __asm__ volatile("" : "+v"(x8z));
  f32x4 acc = (f32x4)(0.0f);

#pragma unroll
  for (u32 k = 0u; k < 8u; k++) {
    const u32 slot = k & 1u;
    const LDSP u8 *ap = hcf_u.up_s.q + c_up * URN_QS + (k << 5);
    const x8_v4i a0 = *(const LDSP x8_v4i *)ap, a1 = *(const LDSP x8_v4i *)(ap + 16u);
    const f32x4 d0v = *(const LDSP f32x4 *)(hcf_u.up_s.d + k * 16u + 8u * h);
    v8i cc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0, true, w0b[slot], x8z, false);
    cc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1, true, w1b[slot], cc, false);
    if (k + 2u < 8u) {
      w0b[slot] = __builtin_bit_cast(x8_v4i, wp[2u * (k + 2u)]);
      w1b[slot] = __builtin_bit_cast(x8_v4i, wp[2u * (k + 2u) + 1u]);
    }
    const float wdk = wda[k];
    acc.x += (wdk * d0v.x) * (float)cc[0];
    acc.y += (wdk * d0v.y) * (float)cc[1];
    acc.z += (wdk * d0v.z) * (float)cc[2];
    acc.w += (wdk * d0v.w) * (float)cc[3];
    __asm__ volatile("" : "+v"(acc));
  }

  float nwv[4], rv[4];
  f32x4 ri = (f32x4)(0.0f);
  if (wv < T) {
    const G float *rnp = (const G float *)((const G u8 *)res_next + (unsigned long)wv * rns) + d0 + l;
    ri = *(const G f32x4 *)((const G u8 *)xn + (unsigned long)wv * xns);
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
    if (pj < T) hcf_u.up_y[pj][16u * wv + c_up] = acca[v];
  }
  lbarrier();
  if (wv < T) {
    const float ria[4] = {ri.x, ri.y, ri.z, ri.w};
    float sum = 0.0f;
#pragma unroll
    for (u32 s = 0; s < 4u; s++) {
      const float xn_v = rv[s] * (ria[s] * nwv[s]);
      sum = __builtin_fmaf(xn_v, urn_fast_sigmoid(hcf_u.up_y[wv][32u * s + l]), sum);
    }
    const float yv = sum * mescale;
    if (out) ((G float *)((G u8 *)out + (unsigned long)wv * bs))[d0 + l] = yv;
    if (qo) hcsh_quant_wave_u32(yv, (d0 + l) >> 5, qo + (unsigned long)wv * qstr, n >> 5);
  }
}

KERNEL ie_hc_fused_xt16(const G float *a, const G float *c, const G float *inj, float escale, G float *res_next,
                        const G float *nw, G float *xn, G u8 *xq, float eps,
                        u32 as, u32 cs, u32 is, u32 rns, u32 xns, u32 qs_str,
                        const G u32 *qw, const G f16 *qs, G float *y, u32 rows, u32 nb, u32 ys, u32 T,
                        G float *part, G u32 *cnt,
                        float sescale, const G u32 *up_qw, const G f16 *up_qs,
                        G float *out, u32 bs, G u8 *qo, u32 qstr, u32 n, float mescale) {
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
    if (l == 0u) hcf_u.dn.da[0][wv] = ss;
    lbarrier();
    const float tot = ((hcf_u.dn.da[0][0] + hcf_u.dn.da[0][1]) + (hcf_u.dn.da[0][2] + hcf_u.dn.da[0][3]))
                    + ((hcf_u.dn.da[0][4] + hcf_u.dn.da[0][5]) + (hcf_u.dn.da[0][6] + hcf_u.dn.da[0][7]));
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

  const unsigned long pbase = ((unsigned long)rg * ks + kidx) * 256ul + (unsigned long)(wv * 2u);
  const u32 nt0 = T < 8u ? T : 8u;
  if (wv < nt0) {
    const G u8 *xt = xq + (unsigned long)wv * qs_str;
    const G u32 *aw = (const G u32 *)xt;
    const G float *da = (const G float *)(xt + 32u * nb);
    const u32 i0 = b_base + l, i1 = b_base + 32u + l;
    hcf_u.dn.a0[wv][l] = *(const G u32x4 *)(aw + i0 * 8u);
    hcf_u.dn.a1[wv][l] = *(const G u32x4 *)(aw + i0 * 8u + 4u);
    hcf_u.dn.da[wv][l] = da[i0];
    hcf_u.dn.a0[wv][l + 32u] = *(const G u32x4 *)(aw + i1 * 8u);
    hcf_u.dn.a1[wv][l + 32u] = *(const G u32x4 *)(aw + i1 * 8u + 4u);
    hcf_u.dn.da[wv][l + 32u] = da[i1];
  }
  lbarrier();
  float m0a = 0.0f, m1a = 0.0f, m0b = 0.0f, m1b = 0.0f;
  if (has0) {
#pragma clang fp contract(off)
    m0a = (float)s0ha; m1a = (float)s1ha; m0b = (float)s0hb; m1b = (float)s1hb;
#pragma clang loop unroll(disable)
    for (u32 t = 0u; t < nt0; t++) {
      const u32x4 a0 = hcf_u.dn.a0[t][l], a1 = hcf_u.dn.a1[t][l];
      const u32x4 b0v = hcf_u.dn.a0[t][l + 32u], b1v = hcf_u.dn.a1[t][l + 32u];
      const float d_0 = hcf_u.dn.da[t][l], d_1 = hcf_u.dn.da[t][l + 32u];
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
      hcf_u.dn.a0[wv][l] = *(const G u32x4 *)(aw + i0 * 8u);
      hcf_u.dn.a1[wv][l] = *(const G u32x4 *)(aw + i0 * 8u + 4u);
      hcf_u.dn.da[wv][l] = da[i0];
      hcf_u.dn.a0[wv][l + 32u] = *(const G u32x4 *)(aw + i1 * 8u);
      hcf_u.dn.a1[wv][l + 32u] = *(const G u32x4 *)(aw + i1 * 8u + 4u);
      hcf_u.dn.da[wv][l + 32u] = da[i1];
    }
    lbarrier();
    if (has0) {
#pragma clang fp contract(off)
#pragma clang loop unroll(disable)
      for (u32 t = 0u; t < nt1; t++) {
        const u32x4 a0 = hcf_u.dn.a0[t][l], a1 = hcf_u.dn.a1[t][l];
        const u32x4 b0v = hcf_u.dn.a0[t][l + 32u], b1v = hcf_u.dn.a1[t][l + 32u];
        const float d_0 = hcf_u.dn.da[t][l], d_1 = hcf_u.dn.da[t][l + 32u];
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
  if (moe_arrive(&cnt[2u + rg], ks)) {
    const u32 t = t0 >> 4, rm = t0 & 15u, r = rg * 16u + rm;
    if (t < T && r < rows) {
      const unsigned long rbase = (unsigned long)rg * ks * 256ul + (unsigned long)t * 16ul + rm;
      float sum = 0.0f;
      for (u32 s = 0u; s < ks; s++) sum += part[rbase + (unsigned long)s * 256ul];
      y[(unsigned long)t * ys + r] = sum;
    }
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
    barrier();
    if (t0 == 0u) __scoped_atomic_fetch_add(&cnt[20], 1u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
  }

  /* Overlapped W_up DRAM prefetch BEFORE polling cnt[20] == 17 */
  const u32 d0 = wg * 32u;
  const u32 h = l >> 4, c_up = l & 15u;
  const u32 rw = (wv >> 1) * n + d0 + (wv & 1u) * 16u;
  const G u32x4 *wp = (const G u32x4 *)((const G u8 *)up_qw + (unsigned long)(rw + c_up) * 8u * 32u);
  const G f16 *srow = up_qs + (unsigned long)(rw + c_up) * 8u;
  urn_h4 sh0 = (urn_h4)((f16)0.0f), sh1 = (urn_h4)((f16)0.0f);
  x8_v4i w0b[2], w1b[2];
  if (wg < 64u) {
    sh0 = *(const G urn_h4 *)srow;
    sh1 = *(const G urn_h4 *)(srow + 4u);
    w0b[0] = __builtin_bit_cast(x8_v4i, wp[0]);
    w1b[0] = __builtin_bit_cast(x8_v4i, wp[1]);
    w0b[1] = __builtin_bit_cast(x8_v4i, wp[2]);
    w1b[1] = __builtin_bit_cast(x8_v4i, wp[3]);
  }
  __builtin_amdgcn_sched_barrier(0);

  if (t0 == 0u) {
    while (__scoped_atomic_load_n(&cnt[20], __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE) < 17u)
      __builtin_amdgcn_s_sleep(1);
    if (__scoped_atomic_fetch_add(&cnt[21], 1u, __ATOMIC_ACQ_REL, __MEMORY_SCOPE_DEVICE) == 67u) {
      __scoped_atomic_store_n(&cnt[20], 0u, __ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
      __scoped_atomic_store_n(&cnt[21], 0u, __ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
    }
  }
  barrier();
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
  if (wg >= 64u) return;

  const u32 los = ys * 4u;
  const u32 ntb = T * 8u;
#pragma clang loop unroll(disable)
  for (u32 tb = wv; tb < ntb; tb += 8u) {
    const u32 tok = tb >> 3, blk = tb & 7u;
    const G float *lt = (const G float *)((const G u8 *)y + (unsigned long)tok * los);
    const float v = lt[blk * 32u + l] * sescale;
    const float yv = v * urn_fast_sigmoid(v);
    const float amax = wave_max_pos(__builtin_fabsf(yv));
    const float d = amax * (1.0f / 127.0f);
    const float inv_d = amax != 0.0f ? (127.0f * hcsh_rcp_nr_x8(amax)) : 0.0f;
    int qi = (int)__builtin_rintf(yv * inv_d);
    qi = qi > 127 ? 127 : (qi < -127 ? -127 : qi);
    const u32 pack4 = hcsh_pack4_i8_x8(qi);
    LDSP u8 *qp = hcf_u.up_s.q + tok * URN_QS;
    if ((l & 3u) == 0u) *(LDSP u32 *)(qp + blk * 32u + l) = pack4;
    if (l == 0u) hcf_u.up_s.d[blk * 16u + ((tok & 1u) * 8u + (tok >> 1))] = d;
  }
  lbarrier();

  const f32x4 wd0 = __builtin_convertvector(sh0, f32x4);
  const f32x4 wd1 = __builtin_convertvector(sh1, f32x4);
  const float wda[8] = {wd0.x, wd0.y, wd0.z, wd0.w, wd1.x, wd1.y, wd1.z, wd1.w};
  v8i x8z = (v8i)(0);
  __asm__ volatile("" : "+v"(x8z));
  f32x4 acc0 = (f32x4)(0.0f), acc1 = (f32x4)(0.0f);

#pragma unroll
  for (u32 k = 0u; k < 8u; k++) {
    const u32 slot = k & 1u;
    const LDSP u8 *ap = hcf_u.up_s.q + c_up * URN_QS + (k << 5);
    const x8_v4i a0 = *(const LDSP x8_v4i *)ap, a1 = *(const LDSP x8_v4i *)(ap + 16u);
    const LDSP f32x4 *dp = (const LDSP f32x4 *)(hcf_u.up_s.d + k * 16u + 8u * h);
    const f32x4 d0v = dp[0], d1v = dp[1];
    v8i cc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0, true, w0b[slot], x8z, false);
    cc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1, true, w1b[slot], cc, false);
    if (k + 2u < 8u) {
      w0b[slot] = __builtin_bit_cast(x8_v4i, wp[2u * (k + 2u)]);
      w1b[slot] = __builtin_bit_cast(x8_v4i, wp[2u * (k + 2u) + 1u]);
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
  if (wv < T) {
    const G float *rnp = (const G float *)((const G u8 *)res_next + (unsigned long)wv * rns) + d0 + l;
    ri0 = *(const G f32x4 *)((const G u8 *)xn + (unsigned long)wv * xns);
#pragma unroll
    for (u32 s = 0; s < 4u; s++) rv0[s] = rnp[s * n];
  }
  if (wv + 8u < T) {
    const G float *rnp = (const G float *)((const G u8 *)res_next + (unsigned long)(wv + 8u) * rns) + d0 + l;
    ri1 = *(const G f32x4 *)((const G u8 *)xn + (unsigned long)(wv + 8u) * xns);
#pragma unroll
    for (u32 s = 0; s < 4u; s++) rv1[s] = rnp[s * n];
  }
  lbarrier();
  const float acca[8] = {acc0.x, acc0.y, acc0.z, acc0.w, acc1.x, acc1.y, acc1.z, acc1.w};
#pragma unroll
  for (u32 v = 0; v < 8u; v++) {
    const u32 pj = 2u * v + h;
    if (pj < T) hcf_u.up_y[pj][16u * wv + c_up] = acca[v];
  }
  lbarrier();
  if (wv < T) {
    const float ria[4] = {ri0.x, ri0.y, ri0.z, ri0.w};
    float sum = 0.0f;
#pragma unroll
    for (u32 s = 0; s < 4u; s++) {
      const float xn_v = rv0[s] * (ria[s] * nwv[s]);
      sum = __builtin_fmaf(xn_v, urn_fast_sigmoid(hcf_u.up_y[wv][32u * s + l]), sum);
    }
    const float yv = sum * mescale;
    if (out) ((G float *)((G u8 *)out + (unsigned long)wv * bs))[d0 + l] = yv;
    if (qo) hcsh_quant_wave_u32(yv, (d0 + l) >> 5, qo + (unsigned long)wv * qstr, n >> 5);
  }
  if (wv + 8u < T) {
    const u32 tok = wv + 8u;
    const float ria[4] = {ri1.x, ri1.y, ri1.z, ri1.w};
    float sum = 0.0f;
#pragma unroll
    for (u32 s = 0; s < 4u; s++) {
      const float xn_v = rv1[s] * (ria[s] * nwv[s]);
      sum = __builtin_fmaf(xn_v, urn_fast_sigmoid(hcf_u.up_y[tok][32u * s + l]), sum);
    }
    const float yv = sum * mescale;
    if (out) ((G float *)((G u8 *)out + (unsigned long)tok * bs))[d0 + l] = yv;
    if (qo) hcsh_quant_wave_u32(yv, (d0 + l) >> 5, qo + (unsigned long)tok * qstr, n >> 5);
  }
}
#endif
