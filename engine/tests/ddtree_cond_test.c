/* ddtree_cond_test.c -- CPU unit tests for batched multi-branch conditioned DFlash2 DDTree:
 * 1. Exact batched (IE_DF_COND_BATCH=1) vs sequential (IE_DF_COND_BATCH=0) parity across
 *    Mode 1, Mode 2, Mode 4, n_br in {2, 3} ({8, 8}, {6, 5, 5}), greedy & temp=1.0, and draft-vocab remap.
 * 2. Mathematical losslessness (Monte Carlo chi-squared & max error over 200k trials) under
 *    adversarial asymmetric branch confidence, 3-branch batched high-entropy, Mode 4 hybrid,
 *    and IE_TREE_STOCH=2, verifying exact target Q8_0 distribution at depth 1 and depth 2.
 * 3. Structural invariants (par[i] < i, no duplicate siblings, q_out normalization, df_trim safety,
 *    context-end bounds, and sequential fallback when df_batch_cfg is NULL or n_br == 1). */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../src/gen.c"

static void set_env_kv(const char *k, const char *v) {
#ifdef _WIN32
  _putenv_s(k, v ? v : "");
#else
  if (v && *v) setenv(k, v, 1);
  else unsetenv(k);
#endif
  ie_env_epoch++;
}

/* Mock DFlash2 backend exercising df_batch_cfg, df_trim row-0 poisoning when unbatched,
 * branch-isolated logits depending on (pos_pass, branch_anchors, br_len, local_s),
 * and optional draft-vocab remapping. */
enum { MOCK_V = 64u, MOCK_DFV = 32u };

typedef struct {
  backend base;
  const model *m;
  const graph *g;
  int armed;
  uint32_t armed_nbr;
  uint32_t armed_len[4];
  uint32_t armed_kv_end;
  float df_logits[16][MOCK_V];
  uint32_t last_T;
  int last_batched;
  uint32_t cfg_calls;
  uint32_t run_calls;
  uint32_t topk_calls;
  int asym_adv; /* 1: adversarial branch-0 confident / branch-1 flat noise */
} mock_df_backend;

static uint32_t mock_hash32(uint32_t x) {
  x ^= x >> 16;
  x *= 0x7feb352du;
  x ^= x >> 15;
  x *= 0x846ca68bu;
  x ^= x >> 16;
  return x;
}

static int mock_df_batch_cfg(backend *bk, uint32_t n_br, const uint32_t *br_len, uint32_t kv_end_pos) {
  mock_df_backend *f = (mock_df_backend *)bk;
  f->armed = 0;
  f->armed_nbr = 0u;
  const char *e = getenv("IE_DF_COND_BATCH");
  if (e && *e && atoi(e) == 0) return 0;
  if (n_br == 0u || !br_len) return 0;
  if (n_br < 2u || n_br > 4u) return 0;
  uint32_t sum = 0u;
  for (uint32_t i = 0u; i < n_br; i++) {
    if (br_len[i] == 0u) return 0;
    f->armed_len[i] = br_len[i];
    sum += br_len[i];
  }
  if (sum > 16u) return 0;
  f->armed = 1;
  f->armed_nbr = n_br;
  f->armed_kv_end = kv_end_pos;
  f->cfg_calls++;
  return 1;
}

/* Fill deterministic logits for one isolated branch [0..len-1] starting at pos. */
static void mock_fill_branch(mock_df_backend *f, uint32_t row_off, const uint32_t *bt,
                             uint32_t len, uint32_t pos, uint32_t nv) {
  /* Branch signature depends on every token in THIS branch (simulating non-causal block attn
   * and 2-tap OP_DF_CONV) plus pos, and NEVER on any other branch. */
  uint32_t bsig = mock_hash32(pos ^ (len * 2654435761u));
  for (uint32_t s = 0u; s < len; s++) bsig = mock_hash32(bsig ^ (bt[s] + 0x9e3779b9u * (s + 1u)));

  const uint32_t anchor = (len >= 2u && bt[1] != f->m->df->mask) ? bt[1] : bt[0];
  for (uint32_t s = 0u; s < len; s++) {
    float *row = f->df_logits[row_off + s];
    if (f->asym_adv) {
      /* Adversarial distribution: anchor 0 -> ultra-peaked (H ~ 0.05), anchor 1 -> flat noise (H ~ 2.8),
       * other anchors -> moderate entropy. Draft logits stay strictly target-independent. */
      for (uint32_t v = 0u; v < nv; v++) {
        if (anchor == 0u) {
          row[v] = (v == ((s + 2u) % nv)) ? 8.0f : 0.0f;
        } else if (anchor == 1u) {
          row[v] = 0.05f * (float)((v + s) % 5u);
        } else {
          const uint32_t h = mock_hash32(bsig ^ (s * 131u) ^ (v * 17u));
          row[v] = ((float)(h & 1023u) / 1024.0f) * 3.0f - (v < 8u ? 0.0f : 4.0f);
        }
      }
    } else {
      for (uint32_t v = 0u; v < nv; v++) {
        const uint32_t h = mock_hash32(bsig ^ (s * 1009u) ^ (v * 9176u));
        const float base = ((float)(h & 4095u) / 4096.0f) * 4.5f;
        const float boost = (v == ((anchor + s + 1u) % nv)) ? 2.8f
                                                            : (v == ((anchor + s + 3u) % nv) ? 1.9f : 0.0f);
        row[v] = base + boost;
      }
    }
  }
}

static void mock_run(backend *bk, int sec, const uint32_t *toks, uint32_t T, uint32_t pos,
                     int last_only, uint32_t *out, float *prob) {
  (void)last_only;
  (void)out;
  (void)prob;
  mock_df_backend *f = (mock_df_backend *)bk;
  if (sec != 3) {
    fprintf(stderr, "mock_run: unexpected sec=%d\n", sec);
    exit(2);
  }
  f->run_calls++;
  f->last_T = T;
  const uint32_t nv = f->m->df_head.rows ? f->m->df_head.rows : f->m->vocab;
  if (f->armed) {
    f->last_batched = 1;
    uint32_t off = 0u;
    for (uint32_t br = 0u; br < f->armed_nbr; br++) {
      mock_fill_branch(f, off, toks + off, f->armed_len[br], pos, nv);
      off += f->armed_len[br];
    }
    if (off != T) {
      fprintf(stderr, "mock_run: armed sum %u != T %u\n", off, T);
      exit(2);
    }
    /* Contract: auto-clear armed state at the end of sec == 3. */
    f->armed = 0;
    f->armed_nbr = 0u;
  } else {
    f->last_batched = 0;
    mock_fill_branch(f, 0u, toks, T, pos, nv);
    /* Simulate df_trim on unbatched T >= 3: poison row 0 with NaN to prove callers never read it. */
    if (T >= 3u) {
      for (uint32_t v = 0u; v < nv; v++) f->df_logits[0][v] = NAN;
    }
  }
}

static int mock_topk(backend *bk, int id, uint32_t r0, uint32_t n, uint32_t nv, uint32_t K,
                     float *val, uint32_t *idx) {
  mock_df_backend *f = (mock_df_backend *)bk;
  if (id != f->g->df_logits || r0 + n > f->last_T || K == 0u || K > 64u || nv > MOCK_V) return 0;
  f->topk_calls++;
  for (uint32_t r = 0u; r < n; r++) {
    const float *row = f->df_logits[r0 + r];
    uint32_t ord[MOCK_V];
    for (uint32_t v = 0u; v < nv; v++) {
      if (!isfinite(row[v])) {
        fprintf(stderr, "mock_topk: read poisoned row %u (df_trim violation!)\n", r0 + r);
        exit(2);
      }
      ord[v] = v;
    }
    for (uint32_t a = 1u; a < nv; a++) {
      const uint32_t id_a = ord[a];
      const float va = row[id_a];
      uint32_t j = a;
      while (j && (row[ord[j - 1u]] < va || (row[ord[j - 1u]] == va && ord[j - 1u] > id_a)))
        ord[j] = ord[j - 1u], j--;
      ord[j] = id_a;
    }
    for (uint32_t c = 0u; c < K; c++) {
      const uint32_t v = c < nv ? ord[c] : 0u;
      val[(size_t)r * K + c] = c < nv ? row[v] : -1e30f;
      idx[(size_t)r * K + c] = v;
    }
  }
  return 1;
}

static void check_tree_invariants(const char *tag, uint32_t tn, uint32_t tP, uint32_t B,
                                  const uint32_t *tok, const uint8_t *par, const mtp_qdist *q_out,
                                  int check_q) {
  if (tn < 1u || tn > B + 1u || tn > 16u) {
    fprintf(stderr, "%s: invalid tn=%u (B=%u)\n", tag, tn, B);
    exit(1);
  }
  if (tok[0] != tP || par[0] != 0u) {
    fprintf(stderr, "%s: bad root tok=%u par=%u\n", tag, tok[0], par[0]);
    exit(1);
  }
  uint8_t nch[16] = {0};
  for (uint32_t i = 1u; i < tn; i++) {
    if (par[i] >= i) {
      fprintf(stderr, "%s: par[%u]=%u >= %u\n", tag, i, par[i], i);
      exit(1);
    }
    nch[par[i]]++;
    for (uint32_t j = 1u; j < i; j++) {
      if (par[j] == par[i] && tok[j] == tok[i]) {
        fprintf(stderr, "%s: duplicate sibling tok=%u under parent %u\n", tag, tok[i], par[i]);
        exit(1);
      }
    }
  }
  if (check_q) {
    for (uint32_t i = 0u; i < tn; i++) {
      if (q_out[i].n > 0u) {
        if (q_out[i].n_stoch == 0u || q_out[i].n_stoch > nch[i]) {
          fprintf(stderr, "%s: node %u bad n_stoch=%u nch=%u\n", tag, i, q_out[i].n_stoch, nch[i]);
          exit(1);
        }
        double s = 0.0;
        for (uint32_t c = 0u; c < q_out[i].n; c++) {
          if (!(q_out[i].q[c] > 0.0) || !isfinite(q_out[i].q[c])) {
            fprintf(stderr, "%s: node %u invalid q[%u]=%.6g\n", tag, i, c, q_out[i].q[c]);
            exit(1);
          }
          s += q_out[i].q[c];
        }
        if (fabs(s - 1.0) > 1e-9) {
          fprintf(stderr, "%s: node %u q sum=%.12f != 1\n", tag, i, s);
          exit(1);
        }
      }
    }
  }
}

static void fill_pass1(float *uv, uint32_t *ci, uint32_t rows, uint32_t K, int high_ent) {
  for (uint32_t r = 0u; r < rows; r++) {
    for (uint32_t c = 0u; c < K; c++) {
      ci[r * K + c] = (c + r) % MOCK_V;
      if (r == 0u && high_ent == 2) {
        /* Confident root (p0_top1 ~ 0.92) for Mode 4 -> Mode 3 deep extension */
        uv[r * K + c] = (c == 0u) ? 5.2f : (0.5f - 0.1f * (float)c);
      } else if (r == 0u && high_ent == 1) {
        /* Flat high-entropy root (p0_top1 ~ 0.24) -> triggers 3-branch {6, 5, 5} */
        uv[r * K + c] = (c < 8u) ? (2.2f - 0.22f * (float)c) : -2.0f;
      } else if (r == 0u) {
        /* 2-way fork (p0_top1 ~ 0.56, p1 ~ 0.34) -> triggers 2-branch {8, 8} */
        uv[r * K + c] = (c == 0u) ? 3.5f : (c == 1u ? 3.0f : (1.2f - 0.3f * (float)c));
      } else {
        uv[r * K + c] = (c == 0u) ? (high_ent == 2 ? 4.8f : 3.2f) : (1.4f - 0.25f * (float)c);
      }
    }
  }
}

static void test_batch_vs_seq_parity(void) {
  static const float vc[16] = {19.70f, 25.17f, 27.94f, 29.81f, 30.64f, 32.68f, 35.14f, 37.15f,
                               38.80f, 41.65f, 42.87f, 44.57f, 46.18f, 47.60f, 48.78f, 50.16f};
  dflash df = {0};
  df.n_layer = 5u; df.block = 8u; df.mask = 63u; df.top_k = 16u;
  df_layer layers[5] = {{0}};
  layers[0].wqkv.rows = 2560u; layers[0].wqkv.kind = MAT_Q4K;
  df.l = layers;

  model m = {0};
  m.arch = ARCH_QWEN4;
  m.vocab = MOCK_V;
  m.df = &df;
  m.dv_n = MOCK_DFV / 2u; /* remap rows [16..31] -> [48..63] via model_draft_tok */
  m.dv_s = MOCK_V - (MOCK_DFV / 2u);

  graph g = {0};
  g.T = 16u;
  g.n_ctx = 512u;
  g.df_logits = 7;

  mock_df_backend fb = {0};
  fb.base.df_batch_cfg = mock_df_batch_cfg;
  fb.base.run = mock_run;
  fb.base.topk = mock_topk;
  fb.m = &m;
  fb.g = &g;

  const uint32_t K = 20u, rows = 7u, B = 15u, P = 64u, tP = 5u;
  float uv[16u * 64u];
  uint32_t ci[16u * 64u];

  struct {
    const char *name;
    const char *mode;
    const char *br;
    int high_ent;
    float temp;
    int use_df_head;
    uint32_t exp_br;
  } cases[] = {
      {"mode1_br2_samp", "1", "2", 0, 1.0f, 0, 2u},
      {"mode1_br3_samp", "1", "3", 1, 1.0f, 0, 3u},
      {"mode2_br2_samp", "2", "2", 0, 1.0f, 0, 2u},
      {"mode2_br3_samp", "2", "3", 1, 1.0f, 1, 3u},
      {"mode4_br3_high", "4", "3", 1, 1.0f, 1, 3u},
      {"mode4_ext_conf", "4", "3", 2, 1.0f, 0, 0u},
      {"mode1_br2_greedy", "1", "2", 0, 0.0f, 0, 2u},
      {"mode1_br3_greedy", "1", "3", 1, 0.0f, 1, 3u},
  };

  for (size_t ci_case = 0; ci_case < sizeof(cases) / sizeof(cases[0]); ci_case++) {
    m.df_head.rows = cases[ci_case].use_df_head ? MOCK_DFV : 0u;
    m.df_head.kind = MAT_Q4K;
    fill_pass1(uv, ci, rows, K, cases[ci_case].high_ent);

    sampler sp = {0};
    sp.temp = cases[ci_case].temp;
    sp.top_p = 0.95f;
    sp.top_k = 20u;
    sp.vocab = MOCK_V;

    set_env_kv("IE_DF_COND_TREE", cases[ci_case].mode);
    set_env_kv("IE_DF_COND_BR", cases[ci_case].br);
    set_env_kv("IE_DF_COND_LEN", "7");
    set_env_kv("IE_DF_COND_TD", "0"); /* isolate batch vs seq logit/tree parity */
    set_env_kv("IE_DF_COND_PMAX", "0.85");
    set_env_kv("IE_DF_COND_REM3", "0.18");
    set_env_kv("IE_TREE_CAL", "1");
    set_env_kv("IE_TREE_STOCH", "1");

    /* Run batched (IE_DF_COND_BATCH=1) */
    set_env_kv("IE_DF_COND_BATCH", "1");
    fb.cfg_calls = fb.run_calls = fb.topk_calls = 0u;
    uint32_t tok_b[16];
    uint8_t par_b[16];
    mtp_qdist q_b[16];
    float ea_b = 0.0f;
    uint64_t rng_b = 0x123456789ABCDEF1ull;
    const uint32_t tn_b = dd_tree_cond(&fb.base, &m, &g, P, uv, ci, K, rows, B, 0.05f, tP,
                                       tok_b, par_b, vc, 1.45f, &sp, MOCK_V, sp.temp > 0.0f, &rng_b, q_b, &ea_b);
    check_tree_invariants(cases[ci_case].name, tn_b, tP, B, tok_b, par_b, q_b, sp.temp > 0.0f);
    if (cases[ci_case].exp_br >= 2u) {
      if (fb.cfg_calls != 1u || fb.run_calls != 1u || fb.topk_calls != 1u) {
        fprintf(stderr, "%s: expected 1 batched pass (cfg=%u run=%u topk=%u)\n",
                cases[ci_case].name, fb.cfg_calls, fb.run_calls, fb.topk_calls);
        exit(1);
      }
    }

    /* Run sequential (IE_DF_COND_BATCH=0) */
    set_env_kv("IE_DF_COND_BATCH", "0");
    fb.cfg_calls = fb.run_calls = fb.topk_calls = 0u;
    uint32_t tok_s[16];
    uint8_t par_s[16];
    mtp_qdist q_s[16];
    float ea_s = 0.0f;
    uint64_t rng_s = 0x123456789ABCDEF1ull;
    const uint32_t tn_s = dd_tree_cond(&fb.base, &m, &g, P, uv, ci, K, rows, B, 0.05f, tP,
                                       tok_s, par_s, vc, 1.45f, &sp, MOCK_V, sp.temp > 0.0f, &rng_s, q_s, &ea_s);
    check_tree_invariants(cases[ci_case].name, tn_s, tP, B, tok_s, par_s, q_s, sp.temp > 0.0f);
    if (cases[ci_case].exp_br >= 2u) {
      if (fb.cfg_calls != 0u || fb.run_calls != cases[ci_case].exp_br || fb.topk_calls != cases[ci_case].exp_br) {
        fprintf(stderr, "%s: expected %u sequential passes (cfg=%u run=%u topk=%u)\n",
                cases[ci_case].name, cases[ci_case].exp_br, fb.cfg_calls, fb.run_calls, fb.topk_calls);
        exit(1);
      }
    }

    /* Assert bit-for-bit tree and q_out parity! */
    if (tn_b != tn_s || memcmp(tok_b, tok_s, tn_b * sizeof(uint32_t)) ||
        memcmp(par_b, par_s, tn_b * sizeof(uint8_t)) ||
        memcmp(q_b, q_s, sizeof q_b) || fabsf(ea_b - ea_s) > 1e-6f) {
      fprintf(stderr, "%s: BATCH vs SEQ PARITY MISMATCH (tn_b=%u tn_s=%u ea_b=%.4f ea_s=%.4f)\n",
              cases[ci_case].name, tn_b, tn_s, ea_b, ea_s);
      exit(1);
    }
  }

  /* Edge cases: n_br == 1 (never calls df_batch_cfg), NULL df_batch_cfg fallback, and ctx boundary */
  m.df_head.rows = 0u;
  fill_pass1(uv, ci, rows, K, 0);
  sampler sp = {0};
  sp.temp = 1.0f; sp.top_p = 0.95f; sp.top_k = 20u; sp.vocab = MOCK_V;
  set_env_kv("IE_DF_COND_TREE", "1");
  set_env_kv("IE_DF_COND_BR", "1");
  set_env_kv("IE_DF_COND_BATCH", "1");
  fb.cfg_calls = fb.run_calls = fb.topk_calls = 0u;
  uint32_t tok_e[16]; uint8_t par_e[16]; mtp_qdist q_e[16]; uint64_t rng_e = 777ull;
  uint32_t tn_e = dd_tree_cond(&fb.base, &m, &g, P, uv, ci, K, rows, B, 0.05f, tP,
                               tok_e, par_e, vc, 1.45f, &sp, MOCK_V, 1, &rng_e, q_e, NULL);
  check_tree_invariants("br1_seq", tn_e, tP, B, tok_e, par_e, q_e, 1);
  if (fb.cfg_calls != 0u || fb.run_calls != 1u) {
    fprintf(stderr, "br1_seq: expected cfg=0 run=1, got cfg=%u run=%u\n", fb.cfg_calls, fb.run_calls);
    exit(1);
  }

  /* NULL df_batch_cfg fallback */
  set_env_kv("IE_DF_COND_BR", "2");
  fb.base.df_batch_cfg = NULL;
  fb.cfg_calls = fb.run_calls = fb.topk_calls = 0u;
  tn_e = dd_tree_cond(&fb.base, &m, &g, P, uv, ci, K, rows, B, 0.05f, tP,
                      tok_e, par_e, vc, 1.45f, &sp, MOCK_V, 1, &rng_e, q_e, NULL);
  check_tree_invariants("null_cfg_fallback", tn_e, tP, B, tok_e, par_e, q_e, 1);
  if (fb.run_calls != 2u) {
    fprintf(stderr, "null_cfg_fallback: expected 2 sequential passes, got %u\n", fb.run_calls);
    exit(1);
  }
  fb.base.df_batch_cfg = mock_df_batch_cfg;

  /* Context-end boundaries: P = n_ctx - 1, n_ctx - 2, n_ctx - 3 */
  for (uint32_t rem_ctx = 1u; rem_ctx <= 4u; rem_ctx++) {
    const uint32_t p_end = g.n_ctx - rem_ctx;
    const uint32_t b_end = rem_ctx > 1u ? rem_ctx - 1u : 1u;
    tn_e = dd_tree_cond(&fb.base, &m, &g, p_end, uv, ci, K, rows, b_end, 0.05f, tP,
                        tok_e, par_e, vc, 1.45f, &sp, MOCK_V, 1, &rng_e, q_e, NULL);
    check_tree_invariants("ctx_boundary", tn_e, tP, b_end, tok_e, par_e, q_e, 1);
  }

  printf("test_batch_vs_seq_parity: PASSED (8 parity modes + edge cases)\n");
}

/* Compute exact target probability vector under (temp, top_k, top_p) matching spec_rej_step. */
static void exact_target_dist(const float *lg, uint32_t V, float temp, uint32_t top_k, float top_p, double *p_out) {
  for (uint32_t i = 0u; i < V; i++) p_out[i] = 0.0;
  uint32_t ord[MOCK_V];
  for (uint32_t i = 0u; i < V; i++) ord[i] = i;
  for (uint32_t a = 1u; a < V; a++) {
    const uint32_t ia = ord[a];
    const float va = lg[ia];
    uint32_t j = a;
    while (j && (lg[ord[j - 1u]] < va || (lg[ord[j - 1u]] == va && ord[j - 1u] > ia)))
      ord[j] = ord[j - 1u], j--;
    ord[j] = ia;
  }
  uint32_t m = top_k < V ? top_k : V;
  double pd[MOCK_V], z = 0.0;
  const float mx = lg[ord[0]];
  for (uint32_t i = 0u; i < m; i++) {
    pd[i] = (double)expf((lg[ord[i]] - mx) / temp);
    z += pd[i];
  }
  if (top_p < 1.0f && m > 1u) {
    double c = 0.0;
    uint32_t keep = 0u;
    while (keep < m && c < (double)top_p * z) c += pd[keep++];
    if (!keep) keep = 1u, c = pd[0];
    m = keep; z = c;
  }
  for (uint32_t i = 0u; i < m; i++) p_out[ord[i]] = pd[i] / z;
}

static void run_lossless_mc(const char *name, const char *mode, const char *br, const char *stoch,
                            int asym_adv, int high_ent, uint32_t trials) {
  static const float vc[16] = {19.70f, 25.17f, 27.94f, 29.81f, 30.64f, 32.68f, 35.14f, 37.15f,
                               38.80f, 41.65f, 42.87f, 44.57f, 46.18f, 47.60f, 48.78f, 50.16f};
  dflash df = {0};
  df.n_layer = 5u; df.block = 8u; df.mask = 63u; df.top_k = 16u;
  df_layer layers[5] = {{0}};
  layers[0].wqkv.rows = 2560u; layers[0].wqkv.kind = MAT_Q4K;
  df.l = layers;

  model m = {0};
  m.arch = ARCH_QWEN4;
  m.vocab = MOCK_V;
  m.df = &df;
  graph g = {0};
  g.T = 16u; g.n_ctx = 512u; g.df_logits = 7;

  mock_df_backend fb = {0};
  fb.base.df_batch_cfg = mock_df_batch_cfg;
  fb.base.run = mock_run;
  fb.base.topk = mock_topk;
  fb.m = &m;
  fb.g = &g;
  fb.asym_adv = asym_adv;

  const uint32_t V_act = 16u, K = 20u, rows = 7u, B = 15u, P = 32u, tP = 3u;
  float uv[16u * 64u];
  uint32_t ci[16u * 64u];
  if (asym_adv) {
    /* Root q: 50% tok 0 (ultra-confident branch), 35% tok 1 (flat-noise branch), 15% others. */
    for (uint32_t r = 0u; r < rows; r++) {
      for (uint32_t c = 0u; c < K; c++) {
        ci[r * K + c] = c % V_act;
        if (r == 0u) {
          uv[r * K + c] = (c == 0u) ? 3.2f : (c == 1u ? 2.85f : (c < 6u ? 1.1f - 0.2f * (float)c : -5.0f));
        } else {
          uv[r * K + c] = (c == 0u) ? 2.5f : (1.0f - 0.15f * (float)c);
        }
      }
    }
  } else {
    fill_pass1(uv, ci, rows, K, high_ent);
    for (uint32_t r = 0u; r < rows; r++)
      for (uint32_t c = 0u; c < K; c++) ci[r * K + c] = c % V_act;
  }

  /* Intentionally mismatched target logits at root and conditioned depth-2 for tok_1 in {0, 1}. */
  float lg_root[MOCK_V], lg_d2[2][MOCK_V];
  for (uint32_t v = 0u; v < MOCK_V; v++) {
    lg_root[v] = (v < V_act) ? ((v == 0u) ? 2.4f : (v == 1u ? 2.7f : (v == 2u ? 1.9f : (1.4f - 0.18f * (float)v)))) : -50.0f;
    lg_d2[0][v] = (v < V_act) ? ((v == 2u) ? 3.1f : (v == 4u ? 2.6f : (1.2f - 0.15f * (float)v))) : -50.0f;
    lg_d2[1][v] = (v < V_act) ? ((v == 5u) ? 2.9f : (v == 1u ? 2.5f : (1.1f - 0.12f * (float)v))) : -50.0f;
  }

  double p_root[MOCK_V], p_d2[2][MOCK_V];
  exact_target_dist(lg_root, MOCK_V, 1.0f, 20u, 0.95f, p_root);
  exact_target_dist(lg_d2[0], MOCK_V, 1.0f, 20u, 0.95f, p_d2[0]);
  exact_target_dist(lg_d2[1], MOCK_V, 1.0f, 20u, 0.95f, p_d2[1]);

  set_env_kv("IE_DF_COND_TREE", mode);
  set_env_kv("IE_DF_COND_BR", br);
  set_env_kv("IE_DF_COND_LEN", "7");
  set_env_kv("IE_DF_COND_BATCH", "1");
  set_env_kv("IE_DF_COND_TD", "1.45");
  set_env_kv("IE_DF_COND_PMAX", "0.88");
  set_env_kv("IE_DF_COND_REM3", "0.18");
  set_env_kv("IE_TREE_CAL", "1");
  set_env_kv("IE_TREE_STOCH", stoch);

  sampler sp = {0};
  sp.temp = 1.0f; sp.top_p = 0.95f; sp.top_k = 20u; sp.vocab = MOCK_V;
  sp.rng = 0xCAFEBABE12345679ull ^ ((uint64_t)trials << 17);
  uint64_t drng = 0x9E3779B97F4A7C15ull ^ ((uint64_t)high_ent * 1009ull + (uint64_t)asym_adv * 7919ull);

  uint64_t cnt_root[MOCK_V] = {0};
  uint64_t cnt_d2[2][MOCK_V] = {{0}}, tot_d2[2] = {0};
  uint64_t acc1_cnt = 0, acc2_cnt = 0, tree_cnt = 0;

  for (uint32_t t = 0u; t < trials; t++) {
    uint32_t ttok[16];
    uint8_t tpar[16];
    mtp_qdist tq[16];
    const uint32_t tn = dd_tree_cond(&fb.base, &m, &g, P, uv, ci, K, rows, B, 0.05f, tP,
                                     ttok, tpar, vc, 1.45f, &sp, MOCK_V, 1, &drng, tq, NULL);
    int is_ch = 1;
    for (uint32_t i = 1u; i < tn; i++) if (tpar[i] != i - 1u) is_ch = 0;
    if (!is_ch) tree_cnt++;

    uint32_t ctok[16], cnode[16], nc = 0u;
    for (uint32_t y = 1u; y < tn; y++)
      if (tpar[y] == 0u) ctok[nc] = ttok[y], cnode[nc] = y, nc++;
    uint32_t acc_node = 0u;
    const uint32_t tok1 = spec_rej_step(&sp, NULL, NULL, 0u, 0, lg_root, MOCK_V, &tq[0], ctok, cnode, nc, &acc_node);
    cnt_root[tok1]++;
    if (acc_node > 0u) {
      acc1_cnt++;
      if (tok1 < 2u) {
        uint32_t ctok2[16], cnode2[16], nc2 = 0u;
        for (uint32_t y = acc_node + 1u; y < tn; y++)
          if (tpar[y] == acc_node) ctok2[nc2] = ttok[y], cnode2[nc2] = y, nc2++;
        uint32_t acc2 = 0u;
        const uint32_t tok2 = spec_rej_step(&sp, NULL, NULL, 0u, 0, lg_d2[tok1], MOCK_V, &tq[acc_node],
                                            ctok2, cnode2, nc2, &acc2);
        cnt_d2[tok1][tok2]++;
        tot_d2[tok1]++;
        if (acc2 > 0u) acc2_cnt++;
      }
    }
  }

  /* Chi-squared goodness-of-fit test on root distribution (df <= 15, crit p=1e-4 ~ 43.8) */
  double chi2 = 0.0, max_err = 0.0;
  uint32_t df_chi = 0u;
  for (uint32_t v = 0u; v < MOCK_V; v++) {
    const double emp = (double)cnt_root[v] / (double)trials;
    const double err = fabs(emp - p_root[v]);
    if (err > max_err) max_err = err;
    if (p_root[v] * (double)trials >= 5.0) {
      const double expc = p_root[v] * (double)trials;
      const double diff = (double)cnt_root[v] - expc;
      chi2 += (diff * diff) / expc;
      df_chi++;
    } else if (p_root[v] == 0.0 && cnt_root[v] > 0u) {
      fprintf(stderr, "%s: emitted zero-prob token %u (%llu times)!\n", name, v, (unsigned long long)cnt_root[v]);
      exit(1);
    }
  }
  const double chi2_limit = (double)(df_chi > 1u ? df_chi - 1u : 1u) + 5.5 * sqrt(2.0 * (double)(df_chi > 1u ? df_chi - 1u : 1u));
  if (chi2 > chi2_limit || max_err > 0.005) {
    fprintf(stderr, "%s: ROOT LOSSLESSNESS FAILED! chi2=%.2f (lim=%.2f, df=%u) max_err=%.5f\n",
            name, chi2, chi2_limit, df_chi > 0u ? df_chi - 1u : 0u, max_err);
    exit(1);
  }

  /* Also verify depth-2 conditional distributions for both accepted branches 0 and 1! */
  double max_d2_chi = 0.0;
  for (uint32_t b_id = 0u; b_id < 2u; b_id++) {
    if (tot_d2[b_id] < 2000u) continue;
    double c2 = 0.0;
    uint32_t df2 = 0u;
    for (uint32_t v = 0u; v < MOCK_V; v++) {
      if (p_d2[b_id][v] * (double)tot_d2[b_id] >= 5.0) {
        const double expc = p_d2[b_id][v] * (double)tot_d2[b_id];
        const double diff = (double)cnt_d2[b_id][v] - expc;
        c2 += (diff * diff) / expc;
        df2++;
      } else if (p_d2[b_id][v] == 0.0 && cnt_d2[b_id][v] > 0u) {
        fprintf(stderr, "%s: d2[%u] emitted zero-prob token %u!\n", name, b_id, v);
        exit(1);
      }
    }
    const double lim2 = (double)(df2 > 1u ? df2 - 1u : 1u) + 5.5 * sqrt(2.0 * (double)(df2 > 1u ? df2 - 1u : 1u));
    if (c2 > lim2) {
      fprintf(stderr, "%s: DEPTH-2[%u] LOSSLESSNESS FAILED! chi2=%.2f (lim=%.2f, n=%llu)\n",
              name, b_id, c2, lim2, (unsigned long long)tot_d2[b_id]);
      exit(1);
    }
    if (c2 > max_d2_chi) max_d2_chi = c2;
  }

  printf("lossless_mc %-22s: PASSED (n=%u chi2=%.2f/%.1f max_err=%.5f d2_chi2=%.2f tree=%.1f%% acc1=%.1f%% acc2=%.1f%%)\n",
         name, trials, chi2, chi2_limit, max_err, max_d2_chi,
         100.0 * (double)tree_cnt / (double)trials, 100.0 * (double)acc1_cnt / (double)trials,
         100.0 * (double)acc2_cnt / (double)trials);
}

int main(void) {
  test_batch_vs_seq_parity();
  run_lossless_mc("asym_adv_m1_br2", "1", "2", "1", 1, 0, 200000u);
  run_lossless_mc("hi_ent_m1_br3", "1", "3", "1", 0, 1, 200000u);
  run_lossless_mc("mode2_inblk_br2", "2", "2", "1", 1, 0, 150000u);
  run_lossless_mc("mode4_ext_conf", "4", "3", "1", 0, 2, 150000u);
  run_lossless_mc("mode4_stoch2_br2", "4", "2", "2", 1, 0, 150000u);
  printf("ddtree_cond_test: ALL PASSED\n");
  return 0;
}
