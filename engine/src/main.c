/* main.c -- ie-run: greedy decode from token ids.
 *   ie-run MODEL.gguf [--backend cpu|gpu] [--tokens 1,2,3] [--n 32]
 *          [--ctx N] [--dump-logits FILE] [--hsaco FILE] [--info]
 * --dump-logits writes one line per step: "pos token l0 l1 ... l(vocab-1)". */
#include <math.h>
#include <string.h>
#include <time.h>

#include "backend.h"
#include "common.h"
#include "gguf.h"
#include "gen.h"
#include "model.h"
#ifdef IE_RUN_VISION
#include "vision.h"
#endif
static void usage(void) {
  fprintf(stderr,
          "usage: ie-run MODEL.gguf [--backend cpu|gpu] [--tokens 1,2,3] [--n 32] [--ctx N]\n"
          "              [--dump-logits FILE] [--hsaco build/ie_kernels.hsaco] [--info]\n"
          "              [--tokens-file FILE] [--ppl [--ppl-first N] [--kld-save FILE | --kld FILE]] [--stop]\n"
          "              [--draft D [--mtp FILE] [--draft-pmin P]] [--chunk N]\n"
          "  --stop: end the generation at the end-of-sequence token\n"
          "  --draft D: speculative decoding with the model's MTP head, up to D = 1 to 8 drafts per step (GPU);\n"
          "             without --draft: 3 when there is an MTP head (--mtp FILE or the model's own), else off; 0: off\n"
          "             --draft-pmin P: stop drafting when the MTP probability of a draft is below P (default 0.6);\n"
          "             --mtp FILE: the MTP head from FILE (default: the model file)\n"
          "  --dflash FILE: with --draft, the drafts from a DFlash 2 drafter (GGUF) instead of the MTP head\n"
          "  --dspark FILE: with --draft, the drafts from a DSpark drafter (GGUF, Inkling-2)\n"
          "  --chunk N: GPU, the prompt in chunks of up to N tokens (1 to 4096; default 4096 for Qwen4 (2048 with --ppl), 1024 for\n"
          "             Inkling-2, else 512; IE_CHUNK overrides)\n"
          "  --temp T [--top-k K] [--top-p P] [--seed S]: sampling (default: greedy)\n"
          "  --kld-save FILE: with --ppl (GPU), write the log probabilities of every scored position (the reference);\n"
          "  --kld FILE: with --ppl (GPU), the KL divergence of each scored position from FILE's (same prompt and first)\n"
          "  --mmproj FILE --image FILE [--image-pad-id ID]: vision input (expands each image_pad token in --tokens)\n"
          "  --suite FILE: load model once and run multiple cases (one case per line in FILE)\n");
  exit(2);
}
/* ---- --suite FILE multi-case runner (single model load, N A/B cases) ---- */
static void ie_setenv_str(const char *k, const char *v) {
#ifdef _WIN32
  _putenv_s(k, v ? v : "");
#else
  if (v) setenv(k, v, 1);
  else unsetenv(k);
#endif
}

static void ie_unsetenv_str(const char *k) {
#ifdef _WIN32
  _putenv_s(k, "");
#else
  unsetenv(k);
#endif
}

static char *ie_strdup_s(const char *s) {
  size_t n = strlen(s) + 1u;
  char *p = malloc(n);
  if (!p) ie_die("out of memory");
  memcpy(p, s, n);
  return p;
}

static uint32_t *parse_token_list(const char *s, uint32_t *out_n) {
  uint32_t n = 0, cap = 64;
  uint32_t *arr = malloc((size_t)cap * 4u);
  if (!arr) ie_die("out of memory");
  const char *p = s;
  while (*p) {
    while (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r' || *p == ',') p++;
    if (!*p) break;
    char *end = NULL;
    unsigned long v = strtoul(p, &end, 10);
    if (end == p) ie_die("bad token id list near: %.32s", p);
    if (n == cap) {
      cap *= 2u;
      arr = realloc(arr, (size_t)cap * 4u);
      if (!arr) ie_die("out of memory");
    }
    arr[n++] = (uint32_t)v;
    p = end;
  }
  if (n == 0) ie_die("empty token list");
  *out_n = n;
  return arr;
}

static uint32_t *load_token_file(const char *tfile, uint32_t *out_n) {
  FILE *tf = fopen(tfile, "rb");
  if (!tf) ie_die("cannot read %s", tfile);
  fseek(tf, 0, SEEK_END);
  long tn = ftell(tf);
  if (tn < 0) ie_die("cannot stat %s", tfile);
  fseek(tf, 0, SEEK_SET);
  char *buf = malloc((size_t)tn + 1u);
  if (!buf) ie_die("out of memory");
  if (tn > 0 && fread(buf, 1, (size_t)tn, tf) != (size_t)tn) ie_die("cannot read %s", tfile);
  buf[tn] = 0;
  fclose(tf);
  uint32_t *arr = parse_token_list(buf, out_n);
  free(buf);
  return arr;
}

typedef struct {
  char *path;
  uint32_t *toks;
  uint32_t n;
} suite_tok_ent;

typedef struct {
  suite_tok_ent *e;
  uint32_t n, cap;
} suite_tok_cache;

static const uint32_t *suite_tok_get(suite_tok_cache *tc, const char *path, uint32_t *out_n) {
  for (uint32_t i = 0; i < tc->n; i++) {
    if (!strcmp(tc->e[i].path, path)) {
      *out_n = tc->e[i].n;
      return tc->e[i].toks;
    }
  }
  if (tc->n == tc->cap) {
    tc->cap = tc->cap ? tc->cap * 2u : 16u;
    tc->e = realloc(tc->e, tc->cap * sizeof *tc->e);
    if (!tc->e) ie_die("out of memory");
  }
  uint32_t n = 0;
  uint32_t *toks = load_token_file(path, &n);
  tc->e[tc->n++] = (suite_tok_ent){ie_strdup_s(path), toks, n};
  *out_n = n;
  return toks;
}

static void suite_tok_free(suite_tok_cache *tc) {
  for (uint32_t i = 0; i < tc->n; i++) free(tc->e[i].path), free(tc->e[i].toks);
  free(tc->e);
  tc->e = NULL;
  tc->n = tc->cap = 0;
}

typedef struct {
  char *k;
  char *v; /* NULL => unset */
} suite_kv;

typedef struct {
  char name[128];
  const uint32_t *prompt;
  uint32_t *owned_prompt;
  uint32_t n_prompt;
  int has_n_gen, n_gen;
  int has_draft; uint32_t draft;
  int has_chunk; uint32_t chunk;
  int has_synth_pos; uint32_t synth_pos;
  int has_verify_bench, verify_bench;
  int has_verify_bench_text, verify_bench_text;
  int has_temp; float temp;
  int has_top_p; float top_p;
  int has_top_k; uint32_t top_k;
  int has_seed; uint64_t seed;
  int has_pmin; float pmin;
  int has_stop, stop;
  int has_ppl, ppl;
  int has_ppl_first; uint32_t ppl_first;
  char *kld_base;
  char *kld_save;
  char *trace_path;
  int has_trace_gpu, trace_gpu;
  int has_trace_stride; uint32_t trace_stride;
  int print_ids, print_text;
  suite_kv *envs;
  uint32_t n_env, cap_env;
} suite_case;

static void suite_case_add_env(suite_case *c, const char *k, const char *v) {
  if (c->n_env == c->cap_env) {
    c->cap_env = c->cap_env ? c->cap_env * 2u : 8u;
    c->envs = realloc(c->envs, c->cap_env * sizeof *c->envs);
    if (!c->envs) ie_die("out of memory");
  }
  c->envs[c->n_env++] = (suite_kv){ie_strdup_s(k), v ? ie_strdup_s(v) : NULL};
}

static int suite_split_tokens(const char *line, char **toks, int max_toks) {
  int nt = 0;
  const char *p = line;
  while (*p) {
    while (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n') p++;
    if (!*p || *p == '#') break;
    if (nt >= max_toks) ie_die("--suite: too many tokens on one line");
    size_t cap = 64, len = 0;
    char *buf = malloc(cap);
    if (!buf) ie_die("out of memory");
    int in_q = 0;
    char qch = 0;
    while (*p) {
      if (!in_q && (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n' || *p == '#')) break;
      if (!in_q && (*p == '"' || *p == '\'')) {
        in_q = 1;
        qch = *p++;
        continue;
      }
      if (in_q && *p == qch) {
        in_q = 0;
        p++;
        continue;
      }
      if (len + 2u >= cap) {
        cap *= 2u;
        buf = realloc(buf, cap);
        if (!buf) ie_die("out of memory");
      }
      buf[len++] = *p++;
    }
    if (in_q) ie_die("--suite: unterminated quote");
    buf[len] = 0;
    toks[nt++] = buf;
  }
  return nt;
}

static suite_case *suite_parse_file(const char *path, suite_tok_cache *tc,
                                    const uint32_t *def_prompt, uint32_t def_n_prompt, uint32_t *out_n) {
  FILE *f = fopen(path, "rb");
  if (!f) ie_die("--suite: cannot read %s", path);
  suite_case *cases = NULL;
  uint32_t nc = 0, cap = 0;
  char line[8192];
  uint32_t lineno = 0;
  while (fgets(line, sizeof line, f)) {
    lineno++;
    char *toks[256];
    int nt = suite_split_tokens(line, toks, 256);
    if (nt == 0) continue;
    if (nc == cap) {
      cap = cap ? cap * 2u : 16u;
      cases = realloc(cases, cap * sizeof *cases);
      if (!cases) ie_die("out of memory");
    }
    suite_case *c = &cases[nc];
    memset(c, 0, sizeof *c);
    snprintf(c->name, sizeof c->name, "case_%u", nc + 1u);
    c->prompt = def_prompt;
    c->n_prompt = def_n_prompt;
    for (int i = 0; i < nt; i++) {
      const char *t = toks[i];
      if (!strcmp(t, "env")) {
        if (i + 1 >= nt) ie_die("--suite %s:%u: 'env' needs KEY=VAL", path, lineno);
        const char *kv = toks[++i];
        const char *eq = strchr(kv, '=');
        if (!eq || eq == kv) ie_die("--suite %s:%u: bad env '%s' (want KEY=VAL)", path, lineno, kv);
        char kbuf[256];
        size_t kl = (size_t)(eq - kv);
        if (kl >= sizeof kbuf) ie_die("--suite %s:%u: env key too long", path, lineno);
        memcpy(kbuf, kv, kl);
        kbuf[kl] = 0;
        const char *val = eq + 1;
        suite_case_add_env(c, kbuf, val[0] ? val : NULL);
      } else if (!strncmp(t, "env:", 4)) {
        const char *kv = t + 4;
        const char *eq = strchr(kv, '=');
        if (!eq || eq == kv) ie_die("--suite %s:%u: bad '%s' (want env:KEY=VAL)", path, lineno, t);
        char kbuf[256];
        size_t kl = (size_t)(eq - kv);
        if (kl >= sizeof kbuf) ie_die("--suite %s:%u: env key too long", path, lineno);
        memcpy(kbuf, kv, kl);
        kbuf[kl] = 0;
        const char *val = eq + 1;
        suite_case_add_env(c, kbuf, val[0] ? val : NULL);
      } else if (!strcmp(t, "unset")) {
        if (i + 1 >= nt) ie_die("--suite %s:%u: 'unset' needs KEY", path, lineno);
        suite_case_add_env(c, toks[++i], NULL);
      } else if (!strncmp(t, "unset:", 6)) {
        suite_case_add_env(c, t + 6, NULL);
      } else {
        const char *eq = strchr(t, '=');
        if (!eq || eq == t) ie_die("--suite %s:%u: expected key=val, got '%s'", path, lineno, t);
        char k[64];
        size_t kl = (size_t)(eq - t);
        if (kl >= sizeof k) ie_die("--suite %s:%u: key too long: %s", path, lineno, t);
        memcpy(k, t, kl);
        k[kl] = 0;
        const char *v = eq + 1;
        if (!strcmp(k, "name")) snprintf(c->name, sizeof c->name, "%s", v);
        else if (!strcmp(k, "tokens") || !strcmp(k, "tokens_file")) {
          free(c->owned_prompt);
          c->owned_prompt = NULL;
          c->prompt = suite_tok_get(tc, v, &c->n_prompt);
        } else if (!strcmp(k, "tokens_ids")) {
          free(c->owned_prompt);
          c->owned_prompt = parse_token_list(v, &c->n_prompt);
          c->prompt = c->owned_prompt;
        } else if (!strcmp(k, "n")) { c->has_n_gen = 1; c->n_gen = atoi(v); }
        else if (!strcmp(k, "draft")) { c->has_draft = 1; c->draft = (uint32_t)atoi(v); }
        else if (!strcmp(k, "chunk")) { c->has_chunk = 1; c->chunk = (uint32_t)atoi(v); }
        else if (!strcmp(k, "synth_pos")) { c->has_synth_pos = 1; c->synth_pos = (uint32_t)strtoul(v, NULL, 10); }
        else if (!strcmp(k, "verify_bench")) { c->has_verify_bench = 1; c->verify_bench = atoi(v); }
        else if (!strcmp(k, "verify_bench_text")) { c->has_verify_bench_text = 1; c->verify_bench_text = atoi(v); }
        else if (!strcmp(k, "temp")) { c->has_temp = 1; c->temp = (float)atof(v); }
        else if (!strcmp(k, "top_p")) { c->has_top_p = 1; c->top_p = (float)atof(v); }
        else if (!strcmp(k, "top_k")) { c->has_top_k = 1; c->top_k = (uint32_t)atoi(v); }
        else if (!strcmp(k, "seed")) { c->has_seed = 1; c->seed = strtoull(v, NULL, 10); }
        else if (!strcmp(k, "pmin")) { c->has_pmin = 1; c->pmin = (float)atof(v); }
        else if (!strcmp(k, "stop")) { c->has_stop = 1; c->stop = atoi(v) != 0; }
        else if (!strcmp(k, "ppl")) { c->has_ppl = 1; c->ppl = atoi(v) != 0; }
        else if (!strcmp(k, "ppl_first")) { c->has_ppl_first = 1; c->ppl_first = (uint32_t)atoi(v); }
        else if (!strcmp(k, "kld")) { free(c->kld_base); c->kld_base = v[0] ? ie_strdup_s(v) : NULL; }
        else if (!strcmp(k, "kld_save")) { free(c->kld_save); c->kld_save = v[0] ? ie_strdup_s(v) : NULL; }
        else if (!strcmp(k, "trace")) { free(c->trace_path); c->trace_path = v[0] ? ie_strdup_s(v) : NULL; }
        else if (!strcmp(k, "trace_gpu")) { c->has_trace_gpu = 1; c->trace_gpu = atoi(v) != 0; }
        else if (!strcmp(k, "trace_stride")) { c->has_trace_stride = 1; c->trace_stride = (uint32_t)strtoul(v, NULL, 10); }
        else if (!strcmp(k, "print_ids")) { c->print_ids = atoi(v) != 0; }
        else if (!strcmp(k, "print_text")) { c->print_text = atoi(v) != 0; }
        else ie_die("--suite %s:%u: unknown key '%s'", path, lineno, k);
      }
    }
    for (int i = 0; i < nt; i++) free(toks[i]);
    if (c->kld_base || c->kld_save) { c->has_ppl = 1; c->ppl = 1; }
    nc++;
  }
  fclose(f);
  if (nc == 0) ie_die("--suite: no cases in %s", path);
  *out_n = nc;
  return cases;
}

static void suite_cases_free(suite_case *cases, uint32_t nc) {
  for (uint32_t i = 0; i < nc; i++) {
    free(cases[i].owned_prompt);
    free(cases[i].kld_base);
    free(cases[i].kld_save);
    free(cases[i].trace_path);
    for (uint32_t j = 0; j < cases[i].n_env; j++) {
      free(cases[i].envs[j].k);
      free(cases[i].envs[j].v);
    }
    free(cases[i].envs);
  }
  free(cases);
}

typedef struct {
  suite_kv *saved;
  uint32_t n, cap;
} env_txn;

static void env_txn_save(env_txn *tx, const char *k) {
  for (uint32_t i = 0; i < tx->n; i++)
    if (!strcmp(tx->saved[i].k, k)) return;
  if (tx->n == tx->cap) {
    tx->cap = tx->cap ? tx->cap * 2u : 16u;
    tx->saved = realloc(tx->saved, tx->cap * sizeof *tx->saved);
    if (!tx->saved) ie_die("out of memory");
  }
  const char *cur = getenv(k);
  tx->saved[tx->n++] = (suite_kv){ie_strdup_s(k), cur ? ie_strdup_s(cur) : NULL};
}

static void env_txn_set(env_txn *tx, const char *k, const char *v) {
  env_txn_save(tx, k);
  if (v) ie_setenv_str(k, v);
  else ie_unsetenv_str(k);
}

static void env_txn_restore(env_txn *tx) {
  for (uint32_t i = 0; i < tx->n; i++) {
    if (tx->saved[i].v) ie_setenv_str(tx->saved[i].k, tx->saved[i].v);
    else ie_unsetenv_str(tx->saved[i].k);
    free(tx->saved[i].k);
    free(tx->saved[i].v);
  }
  free(tx->saved);
  tx->saved = NULL;
  tx->n = tx->cap = 0;
}

static uint64_t fnv1a64_u32(const uint32_t *a, uint32_t n) {
  uint64_t h = 14695981039346656037ull;
  for (uint32_t i = 0; i < n; i++) {
    uint32_t x = a[i];
    for (int k = 0; k < 4; k++) {
      h ^= (uint64_t)((x >> (8 * k)) & 0xFFu);
      h *= 1099511628211ull;
    }
  }
  return h;
}

static int suite_case_wants_vbench(const suite_case *c) {
  if (c->has_verify_bench && c->verify_bench > 0) return 1;
  for (uint32_t j = 0; j < c->n_env; j++) {
    if (!strcmp(c->envs[j].k, "IE_VERIFY_BENCH") && c->envs[j].v && c->envs[j].v[0] && c->envs[j].v[0] != '0')
      return 1;
  }
  return 0;
}

static int suite_case_wants_dsa(const suite_case *c) {
  for (uint32_t j = 0; j < c->n_env; j++) {
    if (!strcmp(c->envs[j].k, "IE_DSA") && c->envs[j].v && atoi(c->envs[j].v) > 0)
      return 1;
  }
  return 0;
}


int main(int argc, char **argv) {
  const char *mtp_path = NULL, *df_path = NULL, *ds_path = NULL;
  uint32_t draft = DRAFT_AUTO, chunk = 0, top_k = 0; /* chunk 0: by the model (flint 512, else 256) */
  float temp = 0.0f, top_p = 1.0f, pmin = 0.6f;
  uint64_t seed = 1;
  const char *path = NULL, *be = "cpu", *toks = "1", *dump = NULL, *hsaco = "build/ie_kernels.hsaco", *tfile = NULL;
  const char *kld_save = NULL, *kld_base = NULL;
  const char *mmproj_path = NULL, *suite_path = NULL;
  const char *img_paths[16];
  uint32_t n_img_args = 0;
  int64_t img_pad_override = -1;
  int n_gen = 32, info = 0, ppl = 0, stop = 0;
  uint32_t ppl_first = 0;
  uint32_t n_ctx = 0;
  for (int i = 1; i < argc; i++) {
    if (!strcmp(argv[i], "--backend") && i + 1 < argc) be = argv[++i];
    else if (!strcmp(argv[i], "--tokens") && i + 1 < argc) toks = argv[++i];
    else if (!strcmp(argv[i], "--n") && i + 1 < argc) n_gen = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--ctx") && i + 1 < argc) n_ctx = (uint32_t)atoi(argv[++i]);
    else if (!strcmp(argv[i], "--dump-logits") && i + 1 < argc) dump = argv[++i];
    else if (!strcmp(argv[i], "--hsaco") && i + 1 < argc) hsaco = argv[++i];
    else if (!strcmp(argv[i], "--info")) info = 1;
    else if (!strcmp(argv[i], "--tokens-file") && i + 1 < argc) tfile = argv[++i];
    else if (!strcmp(argv[i], "--ppl")) ppl = 1;
    else if (!strcmp(argv[i], "--stop")) stop = 1;
    else if (!strcmp(argv[i], "--draft") && i + 1 < argc) draft = (uint32_t)atoi(argv[++i]);
    else if (!strcmp(argv[i], "--mtp") && i + 1 < argc) mtp_path = argv[++i];
    else if (!strcmp(argv[i], "--dflash") && i + 1 < argc) df_path = argv[++i];
    else if (!strcmp(argv[i], "--dspark") && i + 1 < argc) ds_path = argv[++i];
    else if (!strcmp(argv[i], "--chunk") && i + 1 < argc) chunk = (uint32_t)atoi(argv[++i]);
    else if (!strcmp(argv[i], "--draft-pmin") && i + 1 < argc) pmin = (float)atof(argv[++i]);
    else if (!strcmp(argv[i], "--temp") && i + 1 < argc) temp = (float)atof(argv[++i]);
    else if (!strcmp(argv[i], "--top-k") && i + 1 < argc) top_k = (uint32_t)atoi(argv[++i]);
    else if (!strcmp(argv[i], "--top-p") && i + 1 < argc) top_p = (float)atof(argv[++i]);
    else if (!strcmp(argv[i], "--seed") && i + 1 < argc) seed = strtoull(argv[++i], NULL, 10);
    else if (!strcmp(argv[i], "--ppl-first") && i + 1 < argc) ppl_first = (uint32_t)atoi(argv[++i]);
    else if (!strcmp(argv[i], "--kld-save") && i + 1 < argc) kld_save = argv[++i];
    else if (!strcmp(argv[i], "--kld") && i + 1 < argc) kld_base = argv[++i];
    else if (!strcmp(argv[i], "--suite") && i + 1 < argc) suite_path = argv[++i];
    else if (!strcmp(argv[i], "--mmproj") && i + 1 < argc) mmproj_path = argv[++i];
    else if (!strcmp(argv[i], "--image") && i + 1 < argc) {
      if (n_img_args >= 16u) ie_die("--image: at most 16 images");
      img_paths[n_img_args++] = argv[++i];
    } else if (!strcmp(argv[i], "--image-pad-id") && i + 1 < argc) img_pad_override = atoll(argv[++i]);
    else if (argv[i][0] != '-' && !path) path = argv[i];
    else usage();
  }
  if (!path || n_gen < 0) usage();

  /* --tokens-file: token ids separated by commas or white space */
  char *tbuf = NULL;
  if (tfile) {
    FILE *tf = fopen(tfile, "rb");
    if (!tf) ie_die("cannot read %s", tfile);
    fseek(tf, 0, SEEK_END);
    long tn = ftell(tf);
    fseek(tf, 0, SEEK_SET);
    tbuf = malloc((size_t)tn + 1);
    if (fread(tbuf, 1, (size_t)tn, tf) != (size_t)tn) ie_die("cannot read %s", tfile);
    tbuf[tn] = 0;
    fclose(tf);
    for (char *c = tbuf; *c; c++)
      if (*c == ' ' || *c == '\n' || *c == '\t' || *c == '\r') *c = ',';
    while (tn > 0 && tbuf[tn - 1] == ',') tbuf[--tn] = 0;
    toks = tbuf;
  }
  /* --ppl: the prompt only (no generation); score the next-token
   * probability at each position >= ppl_first */
  if (ppl) n_gen = 0;

  /* prompt token ids */
  uint32_t n_prompt = 0, cap = 16, *prompt = malloc(cap * 4);
  for (const char *p = toks; *p;) {
    char *end;
    unsigned long v = strtoul(p, &end, 10);
    if (end == p) ie_die("bad --tokens list: %s", toks);
    if (n_prompt == cap) prompt = realloc(prompt, (cap *= 2) * 4);
    prompt[n_prompt++] = (uint32_t)v;
    p = *end == ',' ? end + 1 : end;
  }
  if (n_prompt == 0) ie_die("empty prompt");

  gguf_file g;
  gguf_open(&g, path);
  gguf_overlay(&g);
  /* GPU: weights go to the device during the load (IE_STREAM=0: after) */
  const char *se = getenv("IE_STREAM");
  if (!strcmp(be, "gpu") && !(se && se[0] == '0')) gpu_stream_init();
  if (info) gguf_print(&g, stderr);
  model m;
  model_load(&m, &g);
  suite_tok_cache suite_tcache = {0};
  suite_case *suite_cases = NULL;
  uint32_t n_suite_cases = 0;
  int suite_any_ppl = ppl, suite_any_dsa = 0;
  uint32_t suite_max_chunk = chunk;
  if (suite_path) {
    suite_cases = suite_parse_file(suite_path, &suite_tcache, prompt, n_prompt, &n_suite_cases);
    uint32_t max_d = (draft == DRAFT_AUTO) ? 0u : draft;
    int any_gen = 0, any_vb = 0;
    for (uint32_t ci = 0; ci < n_suite_cases; ci++) {
      const suite_case *sc = &suite_cases[ci];
      if (sc->has_ppl && sc->ppl) suite_any_ppl = 1;
      if (sc->kld_base || sc->kld_save) suite_any_ppl = 1;
      if (suite_case_wants_dsa(sc)) suite_any_dsa = 1;
      if (sc->has_chunk && sc->chunk > suite_max_chunk) suite_max_chunk = sc->chunk;
      if (suite_case_wants_vbench(sc)) any_vb = 1;
      if (sc->has_draft) {
        if (sc->draft > max_d) max_d = sc->draft;
      } else {
        int ng = sc->has_n_gen ? sc->n_gen : n_gen;
        if (!(sc->has_ppl && sc->ppl) && ng > 0) any_gen = 1;
      }
    }
    if (draft == DRAFT_AUTO) {
      if (max_d > 0u) draft = max_d;
      else if (!strcmp(be, "gpu") && !dump && (any_gen || any_vb) && (mtp_path || gguf_has_mtp(&g) || df_path || ds_path))
        draft = MTP_DRAFT_DEFAULT;
      else if (!strcmp(be, "gpu") && !dump && any_vb)
        draft = 1u;
      else
        draft = 0u;
    } else if (max_d > draft) {
      draft = max_d;
    }
  }
  gguf_file g2;
  if (draft == DRAFT_AUTO) /* no --draft: drafts if there is a head, on the GPU, when generating */
    draft = !strcmp(be, "gpu") && !ppl && !dump && n_gen > 0 && (mtp_path || gguf_has_mtp(&g) || df_path || ds_path) ? MTP_DRAFT_DEFAULT : 0u;
  if (draft) {
    if (draft > MTP_DRAFT_MAX || (!suite_path && ppl) || dump || strcmp(be, "gpu")) ie_die("--draft: 1 to 8, GPU only, not with --ppl or --dump-logits");
    spec_set_draft(draft);
  }
  const int lookup_only = getenv("IE_LOOKUP_ONLY") && getenv("IE_LOOKUP_ONLY")[0] != '0';
  if (draft && !lookup_only && (mtp_path || gguf_has_mtp(&g) || (!df_path && !ds_path))) { /* a DFlash/DSpark drafter alone needs no MTP head */
    if (mtp_path) gguf_open(&g2, mtp_path);
    if (model_load_mtp(&m, mtp_path ? &g2 : &g)) {
      const char *dh = getenv("IE_DRAFT_HEAD"); /* q8: the drafts use the Q8_0 output matrix */
      if (!(dh && !strcmp(dh, "q8"))) model_make_draft_head(&m, &g);
    } else if (mtp_path) {
      ie_die("no MTP head (blk.N.nextn.*) in %s", mtp_path);
    } else {
      fprintf(stderr, "spec: suffix/SAM lookup-only drafting (D=%u, no MTP/DFlash)\n", draft);
    }
  } else if (draft && lookup_only) {
    fprintf(stderr, "spec: suffix/SAM lookup-only drafting (D=%u, IE_LOOKUP_ONLY=1)\n", draft);
  } else if (draft && df_path) {
    model_make_draft_head(&m, &g); /* the draft vocabulary: the DFlash head over it (model_make_df_head) */
  }
  gguf_file g3; /* the DFlash drafter: open to the end (the selector reads its codebooks) */
  if (df_path) {
    if (!draft) ie_die("--dflash needs --draft (the verify room and the MTP graph)");
    gguf_open(&g3, df_path);
    if (!model_load_dflash(&m, &g3)) ie_die("%s is not a DFlash drafter", df_path);
    model_make_df_head(&m, &g);
  }
  if (ds_path) {
    if (df_path) ie_die("--dspark and --dflash are mutually exclusive");
    if (draft) {
      gguf_file gds;
      gguf_open(&gds, ds_path);
      if (!model_load_dspark(&m, &gds)) ie_die("%s is not a DSpark drafter", ds_path);
      gguf_close(&gds);
      model_make_ds_head(&m, &g);
    }
  }
  uint32_t synth_pos = 0u;
  {
    const char *spe = getenv("IE_KV_SYNTH_POS");
    if (spe && *spe && atol(spe) > 0) {
      if ((m.arch != ARCH_INKLING2 && m.arch != ARCH_QWEN4 && m.arch != ARCH_QWEN35) || strcmp(be, "gpu") != 0)
        ie_die("IE_KV_SYNTH_POS is only supported for inkling2, qwen4, and qwen35 on GPU");
      synth_pos = (uint32_t)strtoul(spe, NULL, 10);
    }
  }
  if ((mmproj_path != NULL) != (n_img_args > 0u)) {
    if (n_img_args > 0u) ie_die("--image requires --mmproj FILE");
  }
#ifndef IE_RUN_VISION
  if (mmproj_path || n_img_args) ie_die("--mmproj/--image requires building ie-run with -DIE_RUN_VISION (make build/ie-run)");
#endif
  /* Defer n_ctx finalize until after vision image token expansion (below) when images are present. */
  uint32_t n_imgs = 0;
  gen_img *gimgs = NULL;
#ifdef IE_RUN_VISION
  vision_ctx *vc = NULL;
  vision_emb *vembs = NULL;
  if (mmproj_path && n_img_args > 0u) {
    /* Encode on GPU when backend is gpu (gpu_stream_init already initialized HIP), else CPU. */
    vc = vision_open(mmproj_path, !strcmp(be, "gpu") ? hsaco : NULL, m.dim);
    vembs = calloc(n_img_args, sizeof *vembs);
    gimgs = calloc(n_img_args, sizeof *gimgs);
    if (!vembs || !gimgs) ie_die("ie-run: out of memory");
    for (uint32_t k = 0; k < n_img_args; k++) {
      char url_buf[1200], verr[256] = "";
      const char *url = img_paths[k];
      if (strncmp(url, "data:", 5) != 0 && strncmp(url, "file://", 7) != 0) {
        snprintf(url_buf, sizeof url_buf, "file://%s", img_paths[k]);
        url = url_buf;
      }
      if (!vision_encode_url(vc, url, strlen(url), &vembs[k], verr, sizeof verr))
        ie_die("--image %s: %s", img_paths[k], verr);
    }
    uint32_t pad_id = img_pad_override >= 0 ? (uint32_t)img_pad_override
                    : (m.arch == ARCH_QWEN4 && m.ple_img ? m.ple_img
                    : (m.arch == ARCH_INKLING2 ? 200054u : 248056u));
    if (img_pad_override < 0 && m.arch != ARCH_QWEN4 && m.arch != ARCH_INKLING2) {
      /* Auto-detect <|image_pad|> id from GGUF vocab when available. */
      const char *want = "<|image_pad|>";
      for (uint32_t tid = 0; tid < m.vocab; tid++) {
        uint32_t sl = 0;
        char *s = model_detok(&m, tid, &sl);
        const int match = (sl == strlen(want) && !memcmp(s, want, sl));
        free(s);
        if (match) { pad_id = tid; break; }
      }
    }
    uint32_t n_slots = 0;
    for (uint32_t p = 0; p < n_prompt; p++)
      if (prompt[p] == pad_id) n_slots++;
    if (n_slots != n_img_args)
      ie_die("--image count (%u) != occurrences of image_pad token %u in --tokens (%u)", n_img_args, pad_id, n_slots);
    uint32_t new_n = n_prompt;
    for (uint32_t k = 0; k < n_img_args; k++) new_n += vembs[k].n_tok - 1u;
    uint32_t *exp = malloc((size_t)new_n * 4u);
    if (!exp) ie_die("ie-run: out of memory");
    uint32_t w = 0, ik = 0;
    for (uint32_t p = 0; p < n_prompt; p++) {
      if (prompt[p] == pad_id && ik < n_img_args) {
        gimgs[ik] = (gen_img){synth_pos + w, vembs[ik].n_tok, vembs[ik].nx, vembs[ik].ny, vembs[ik].hash, vembs[ik].embd};
        for (uint32_t z = 0; z < vembs[ik].n_tok; z++) exp[w++] = pad_id;
        ik++;
      } else {
        exp[w++] = prompt[p];
      }
    }
    free(prompt);
    prompt = exp;
    n_prompt = w;
    n_imgs = n_img_args;
  }
#endif
  uint32_t need = synth_pos + n_prompt + (uint32_t)n_gen + spec_room(draft);
  if (suite_path) {
    for (uint32_t ci = 0; ci < n_suite_cases; ci++) {
      const suite_case *sc = &suite_cases[ci];
      const uint32_t sp_i = sc->has_synth_pos ? sc->synth_pos : synth_pos;
      const int pp_i = sc->has_ppl ? sc->ppl : ppl;
      const int ng_i = pp_i ? 0 : (sc->has_n_gen ? sc->n_gen : n_gen);
      const uint32_t dr_i = pp_i ? 0u : (sc->has_draft ? sc->draft : draft);
      const uint32_t nd_i = sp_i + sc->n_prompt + (uint32_t)(ng_i > 0 ? ng_i : 0) + spec_room(dr_i ? dr_i : draft);
      if (nd_i > need) need = nd_i;
    }
  }
  if (n_ctx == 0) n_ctx = need;
  if (n_ctx < need) ie_die("--ctx %u is smaller than synth_pos + prompt + n = %u", n_ctx, need);
  fprintf(stderr, "model: %s, %u layers, dim %u, ffn %u, heads %u/%u (hd %u), vocab %u, rope %s, weights %.2f MB\n",
          m.arch == ARCH_QWEN4 ? "qwen4exp" : m.arch == ARCH_INKLING2 ? "inkling2" : m.arch == ARCH_FLINT ? "flint" : m.arch == ARCH_QWEN35 ? "qwen35" : m.arch == ARCH_QWEN2 ? "qwen2" : "llama", m.n_layer, m.dim,
          m.ffn, m.n_head, m.n_kv, m.hd, m.vocab, m.rope == ROPE_NEOX ? "neox" : "norm", m.weight_bytes / 1e6);
  if (m.n_exp)
    fprintf(stderr, "moe: %u experts, %u per token, expert ffn %u, shared ffn %u (weights above: the bytes read per token)\n", m.n_exp,
            m.n_used, m.eff, m.sff);

  if (!chunk && getenv("IE_CHUNK")) chunk = (uint32_t)atoi(getenv("IE_CHUNK"));
  /* MoE: each chunk reads every expert's weights (Qwen4 4K prompt: 2162 ms at 1024, 1823 ms at 4096); --ppl keeps the
   * logits of every position, 2048 x vocab floats at most in the activation arena */
  if (suite_path && suite_max_chunk > chunk) chunk = suite_max_chunk;
  if (!chunk) chunk = m.arch == ARCH_QWEN4 ? (suite_any_ppl ? 2048u : 4096u) : m.arch == ARCH_INKLING2 ? 1024u : 512u;
  if (chunk < 1 || chunk > 4096) ie_die("--chunk: 1 to 4096");
  const int gpu = !strcmp(be, "gpu"), use_pf = gpu && !dump;
  if (!use_pf) chunk = 1;
  else chunk = gpu_chunk_clamp(chunk, &m, n_ctx);
  if ((kld_save || kld_base) && !use_pf) ie_die("--kld-save / --kld: GPU only, not with --dump-logits");
  uint32_t gT = draft ? spec_verify_max() : 1u;
  if (draft + 1u > gT) gT = draft + 1u;
  if (chunk > gT) gT = chunk;
  graph gr;
  graph_build(&gr, &m, n_ctx, gT, draft > 0);
  if (!suite_any_ppl) graph_cap_logits(&gr); /* 16 rows of logits, not one per prompt chunk token (--ppl reads every row) */
  if (gpu) graph_cap_exp_gu(&gr, &m);
  plan_arena(&gr, 1);

  backend *b = NULL;
  if (!strcmp(be, "cpu")) b = cpu_open(&m, &gr);
  else if (!strcmp(be, "gpu")) {
    env_txn dsa_tx = {0};
    if (suite_path && suite_any_dsa && !(getenv("IE_DSA") && atoi(getenv("IE_DSA")) > 0))
      env_txn_set(&dsa_tx, "IE_DSA", "1");
    b = gpu_open(&m, &gr, hsaco);
    env_txn_restore(&dsa_tx);
  } else usage();
  if (!suite_path && synth_pos && b->synth_kv_seed) b->synth_kv_seed(b, synth_pos);
  if (n_imgs) gen_apply_mrope(b, &m, &gr, gimgs, n_imgs, synth_pos + n_prompt, n_ctx);

  FILE *df = dump ? fopen(dump, "w") : NULL;
  if (dump && !df) ie_die("cannot write %s", dump);
  float *logits = malloc(m.vocab * 4);
  int64_t eos_v = -1;
  if (!gguf_get_int(&g, "tokenizer.ggml.eos_token_id", &eos_v)) eos_v = -1;
  const uint32_t n_prompt_eff = synth_pos + n_prompt;
  uint32_t total = n_prompt_eff + (uint32_t)n_gen, tok = prompt[0], *out = malloc((size_t)total * 4);
  for (uint32_t i = 0; i < synth_pos; i++) out[i] = 0xFFFFFFFFu;
  double ms_sum = 0, ms_gen = 0, nll = 0;
  uint32_t n_nll = 0;
  uint32_t n_timed = 0;
  sampler sp = {temp, top_p, top_k, seed * 0x9E3779B97F4A7C15ull + 1, malloc((size_t)m.vocab * 4), malloc((size_t)m.vocab * 4),
                malloc(16 * 64 * 4), malloc(16 * 64 * 4), .dry_reset = -1, .vocab = m.vocab}; /* ie-run: no loop penalty (dry_mult 0) */
  if (!suite_path && temp > 0.0f && (ppl || dump)) ie_die("--temp: not with --ppl or --dump-logits");

  if (suite_path) {
    ie_suite_mode = 1;
    const double t_suite0 = now_ms();
    fprintf(stderr, "suite: running %u cases from %s (single model load, ctx=%u, max_chunk=%u, max_draft=%u)\n",
            n_suite_cases, suite_path, n_ctx, chunk, draft);
    for (uint32_t ci = 0; ci < n_suite_cases; ci++) {
      const suite_case *sc = &suite_cases[ci];
      const double tc0 = now_ms();
      fprintf(stderr, "\n=== SUITE CASE [%u/%u] %s ===\n", ci + 1u, n_suite_cases, sc->name);
      fflush(stdout);
      fflush(stderr);

      env_txn tx = {0};
      if (sc->has_verify_bench) {
        if (sc->verify_bench > 0) {
          char vb[32];
          snprintf(vb, sizeof vb, "%d", sc->verify_bench);
          env_txn_set(&tx, "IE_VERIFY_BENCH", vb);
        } else {
          env_txn_set(&tx, "IE_VERIFY_BENCH", NULL);
        }
      }
      if (sc->has_verify_bench_text) {
        env_txn_set(&tx, "IE_VERIFY_BENCH_TEXT", sc->verify_bench_text ? "1" : NULL);
      }
      if (sc->trace_path) {
        env_txn_set(&tx, "IE_TRACE", sc->trace_path);
      } else if (getenv("IE_TRACE")) {
        env_txn_set(&tx, "IE_TRACE", NULL);
      }
      if (sc->has_trace_gpu) {
        env_txn_set(&tx, "IE_TRACE_GPU", sc->trace_gpu ? "1" : NULL);
      } else if (!sc->trace_path && getenv("IE_TRACE_GPU")) {
        env_txn_set(&tx, "IE_TRACE_GPU", NULL);
      }
      if (sc->has_trace_stride) {
        char ts[32];
        snprintf(ts, sizeof ts, "%u", sc->trace_stride);
        env_txn_set(&tx, "IE_TRACE_GPU_STRIDE", ts);
      }
      for (uint32_t ei = 0; ei < sc->n_env; ei++)
        env_txn_set(&tx, sc->envs[ei].k, sc->envs[ei].v);

      const int c_ppl = sc->has_ppl ? sc->ppl : ppl;
      const uint32_t c_ppl_first = sc->has_ppl_first ? sc->ppl_first : ppl_first;
      const char *c_kld_base = sc->kld_base ? sc->kld_base : (c_ppl ? kld_base : NULL);
      const char *c_kld_save = sc->kld_save ? sc->kld_save : (c_ppl ? kld_save : NULL);
      const int c_vb = suite_case_wants_vbench(sc);
      int c_ngen = sc->has_n_gen ? sc->n_gen : n_gen;
      if (c_ppl) c_ngen = 0;
      if (c_vb && c_ngen < 1) c_ngen = 1;
      uint32_t c_draft = sc->has_draft ? sc->draft : draft;
      if (c_ppl) c_draft = 0;
      if (c_vb && c_draft == 0 && draft > 0) c_draft = draft;
      if (c_draft > draft) ie_die("--suite case '%s': draft=%u exceeds suite max draft=%u", sc->name, c_draft, draft);
      uint32_t c_chunk = sc->has_chunk ? sc->chunk : chunk;
      if (!c_chunk || c_chunk > chunk) c_chunk = chunk;
      const uint32_t c_synth = sc->has_synth_pos ? sc->synth_pos : synth_pos;
      const float c_temp = sc->has_temp ? sc->temp : temp;
      const float c_top_p = sc->has_top_p ? sc->top_p : top_p;
      const uint32_t c_top_k = sc->has_top_k ? sc->top_k : top_k;
      const uint64_t c_seed = sc->has_seed ? sc->seed : seed;
      const float c_pmin = sc->has_pmin ? sc->pmin : pmin;
      const int c_stop = sc->has_stop ? sc->stop : stop;
      const uint32_t *c_prompt = sc->prompt;
      const uint32_t c_np = sc->n_prompt;
      const uint32_t c_np_eff = c_synth + c_np;
      uint32_t c_tot = c_np_eff + (uint32_t)c_ngen;
      if (c_tot + spec_room(c_draft) > n_ctx)
        ie_die("--suite case '%s': synth_pos+prompt+n+spec_room (%u) > ctx (%u)", sc->name, c_tot + spec_room(c_draft), n_ctx);

      ie_env_epoch++;
      if (c_draft) spec_set_draft(c_draft);
      if (b->suite_reset) b->suite_reset(b, c_synth);
      if (n_imgs) gen_apply_mrope(b, &m, &gr, gimgs, n_imgs, c_np_eff, n_ctx);

      uint32_t *c_out = malloc((size_t)(c_tot ? c_tot : 1u) * 4u);
      if (!c_out) ie_die("out of memory");
      for (uint32_t i = 0; i < c_synth; i++) c_out[i] = 0xFFFFFFFFu;
      sp.temp = c_temp;
      sp.top_p = c_top_p;
      sp.top_k = c_top_k;
      sp.rng = c_seed * 0x9E3779B97F4A7C15ull + 1ull;

      uint32_t c_start = 0, c_hrow = 0, c_tok = c_prompt[0];
      double c_pms = 0.0, c_gms = 0.0, c_nll = 0.0, c_kld_mean = -1.0;
      uint32_t c_n_nll = 0, c_steps = 0, c_acc = 0, c_drafted = 0, c_gen = 0;
      double c_ms_gen = 0.0;
      uint32_t c_n_timed = 0;

      if (use_pf) {
        ppl_acc pa = {.on = c_ppl, .first = c_ppl_first};
        uint32_t khd[5] = {0x31444C4Bu, m.vocab, c_ppl_first, c_np, 2166136261u};
        for (uint32_t i = 0; i < c_np; i++)
          for (int k = 0; k < 4; k++) khd[4] = (khd[4] ^ ((c_prompt[i] >> (8 * k)) & 255u)) * 16777619u;
        if (c_kld_save) {
          if (!(pa.ksave = fopen(c_kld_save, "wb"))) ie_die("--suite kld_save: cannot write %s", c_kld_save);
          fwrite(khd, 4, 5, pa.ksave);
        }
        if (c_kld_base) {
          uint32_t h[5];
          if (!(pa.kbase = fopen(c_kld_base, "rb")) || fread(h, 4, 5, pa.kbase) != 5)
            ie_die("--suite kld: cannot read %s", c_kld_base);
          if (memcmp(h, khd, sizeof h)) ie_die("--suite kld: %s mismatch (prompt/vocab/ppl_first)", c_kld_base);
        }
        const double t0 = now_ms();
        const char *dfe_pf = getenv("IE_DFLASH");
        const int dfm_pf = gr.df_feat >= 0 && !(dfe_pf && dfe_pf[0] == '0');
        const int c_pf_mtp = (c_draft > 0) && (!dfm_pf || gen_dflash_auto(&m, &gr) || getenv("IE_TREE_DUMP") || getenv("IE_MTP_CAPTURE") || ie_mtp_cap_file);
        uint32_t first = prefill_at_vis(b, &gr, m.vocab, c_prompt, c_np, c_synth, c_chunk, c_pf_mtp, &pa, &c_hrow, gimgs, n_imgs, m.dim);
        if (pa.ksave) fclose(pa.ksave);
        if (pa.kbase) {
          fclose(pa.kbase);
          float *s = malloc((size_t)(pa.n ? pa.n : 1u) * 4u);
          double sum = 0.0;
          memcpy(s, pa.kl, (size_t)pa.n * 4u);
          for (uint32_t i = 0; i < pa.n; i++) sum += s[i];
          for (uint32_t i = 1; i < pa.n; i++) {
            const float v = s[i];
            uint32_t j = i;
            for (; j > 0 && s[j - 1] > v; j--) s[j] = s[j - 1];
            s[j] = v;
          }
#define SKQ(f) s[(uint32_t)((f) * (pa.n - 1) + 0.5)]
          if (pa.n) {
            c_kld_mean = sum / pa.n;
            printf("kld: %u positions, mean %.6f, median %.6f, p90 %.6f, p99 %.6f, p99.9 %.6f, max %.6f, same top token %.2f%%, "
                   "ppl %.4f (reference %.4f)\n", pa.n, c_kld_mean, SKQ(0.5), SKQ(0.9), SKQ(0.99), SKQ(0.999), s[pa.n - 1],
                   100.0 * pa.ktop / pa.n, exp(pa.nll / pa.n), exp(pa.knll / pa.n));
          }
#undef SKQ
          free(s);
        }
        free(pa.klp), free(pa.kref), free(pa.kl);
        if (c_temp > 0.0f && c_ngen > 0) {
          if (gpu_cands(&sp, b, &gr, c_hrow, 1, m.vocab, sp.cv, sp.ci)) {
            first = sample_cands(&sp, sp.cv, sp.ci, sample_k(&sp, m.vocab));
          } else {
            float *lg = malloc(gr.bufs[gr.logits].stride);
            b->read_rows(b, gr.logits, c_hrow, 1, lg);
            first = sample(&sp, lg, m.vocab);
            free(lg);
          }
        }
        c_pms = now_ms() - t0;
        fprintf(stderr, "prefill: %u tokens in %.1f ms, %.1f tokens/s (chunks of up to %u)\n",
                c_np, c_pms, c_pms > 0.0 ? 1e3 * c_np / c_pms : 0.0, c_chunk);
        c_nll = pa.nll;
        c_n_nll = pa.n;
        memcpy(c_out + c_synth, c_prompt, (size_t)c_np * 4u);
        c_start = c_np_eff;
        c_tok = first;
        if (c_stop && c_np_eff < c_tot && (int64_t)first == eos_v) c_out[c_np_eff] = first, c_tot = c_np_eff + 1u, c_start = c_tot;
      }

      if (c_draft && c_start < c_tot) {
        c_tot = spec_generate(b, &m, &gr, c_out, c_np_eff, c_tot, c_draft, eos_v, c_stop, c_tok, c_hrow, &sp, m.vocab,
                              &c_gms, &c_steps, &c_acc, c_pmin, &c_drafted, NULL, NULL,
                              c_stop ? &eos_v : NULL, c_stop ? 1u : 0u, NULL, NULL);
        if (c_tot > c_np_eff + 1u) c_gen = c_tot - c_np_eff - 1u;
        if (!c_vb) {
          fprintf(stderr, "mtp: %u steps, %u drafts accepted of %u (%.1f%%), %.2f tokens per step\n",
                  c_steps, c_acc, c_drafted, c_drafted ? 100.0 * c_acc / c_drafted : 0.0,
                  c_steps ? (double)c_gen / c_steps : 0.0);
          if (c_gen)
            fprintf(stderr, "gpu: %u tokens in %.1f ms, %.3f ms/token, %.1f tokens/s (speculative, %u drafts)\n",
                    c_gen, c_gms, c_gms / c_gen, 1e3 * c_gen / c_gms, c_draft);
        }
      }

      const double c_tw0 = now_ms();
      const uint32_t c_pw0 = c_start;
      for (uint32_t pos = c_start; !c_draft && pos < c_tot; pos++) {
        double ms = 0.0;
        c_out[pos] = c_tok;
        if (pos + 1u == c_tot) break;
        const int gk = c_temp > 0.0f && !c_ppl && b->topk && sample_k(&sp, m.vocab) <= 64u && !getenv("IE_HOST_TOPK");
        uint32_t next = b->step(b, c_tok, pos, (c_ppl || (c_temp > 0.0f && !gk)) ? logits : NULL, &ms);
        if (c_temp > 0.0f && pos + 1u >= c_np_eff) {
          if (gk && gpu_cands(&sp, b, &gr, 0, 1, m.vocab, sp.cv, sp.ci)) next = sample_cands(&sp, sp.cv, sp.ci, sample_k(&sp, m.vocab));
          else {
            if (gk) b->read_rows(b, gr.logits, 0, 1, logits);
            next = sample(&sp, logits, m.vocab);
          }
        }
        if (c_ppl && pos >= c_ppl_first && pos + 1u < c_np_eff) {
          double mx = logits[0], z = 0.0;
          for (uint32_t i = 1; i < m.vocab; i++) mx = logits[i] > mx ? logits[i] : mx;
          for (uint32_t i = 0; i < m.vocab; i++) z += exp((double)logits[i] - mx);
          c_nll += mx + log(z) - logits[c_prompt[pos + 1u - c_synth]];
          c_n_nll++;
        }
        if (pos >= 1u) c_ms_gen += ms, c_n_timed++;
        c_tok = pos + 1u < c_np_eff ? c_prompt[pos + 1u - c_synth] : next;
        if (c_stop && pos + 1u >= c_np_eff && (int64_t)c_tok == eos_v) {
          c_out[pos + 1u] = c_tok;
          c_tot = pos + 2u;
          break;
        }
      }
      if (!c_draft && c_tot > c_pw0 + 1u) {
        c_gen = c_tot - c_pw0 - 1u;
        c_gms = now_ms() - c_tw0;
        fprintf(stderr, "wall: %.3f ms/token%s\n", c_gms / c_gen, c_temp > 0.0f ? " with sampling" : "");
      }
      if (c_n_timed) {
        double per = c_ms_gen / c_n_timed;
        fprintf(stderr, "%s: %u steps, %.3f ms/token, %.1f tokens/s, weights read %.2f MB/token, %.2f GB/s\n", be,
                c_n_timed, per, 1e3 / per, gr.weight_bytes_per_token / 1e6, gr.weight_bytes_per_token / (per * 1e6));
      }
      if (c_ppl && c_n_nll)
        printf("ppl: %u tokens scored, mean nll %.6f, perplexity %.4f\n", c_n_nll, c_nll / c_n_nll, exp(c_nll / c_n_nll));
      if (sc->print_ids) {
        printf("ids:");
        for (uint32_t i = c_synth; i < c_tot; i++) printf(" %u", c_out[i]);
        printf("\n");
      }
      if (sc->print_text) {
        printf("text: ");
        for (uint32_t i = c_synth; i < c_tot; i++) {
          uint32_t len = 0;
          char *s = model_detok(&m, c_out[i], &len);
          fwrite(s, 1, len, stdout);
          free(s);
        }
        printf("\n");
      }
      const uint32_t gen_start = c_np_eff < c_tot ? c_np_eff : c_tot;
      const uint64_t id_hash = fnv1a64_u32(c_out + gen_start, c_tot - gen_start);
      const double tok_s = (c_gen && c_gms > 0.0) ? (1e3 * c_gen / c_gms) : (c_n_timed && c_ms_gen > 0.0 ? 1e3 * c_n_timed / c_ms_gen : 0.0);
      const double ppl_val = (c_ppl && c_n_nll) ? exp(c_nll / c_n_nll) : 0.0;
      char safe_name[128];
      snprintf(safe_name, sizeof safe_name, "%s", sc->name);
      for (char *p = safe_name; *p; p++)
        if (*p == ' ' || *p == '\t') *p = '_';
      fprintf(stderr,
              "SUITE_SUMMARY case=%s prefill_ms=%.1f gen=%u gen_ms=%.1f tok_s=%.1f mtp=%.2f acc=%u/%u ppl=%.4f kld=%.6f ids_hash=0x%016llx elapsed_ms=%.1f\n",
              safe_name, c_pms, c_gen, c_gms, tok_s, c_steps ? (double)c_gen / c_steps : 0.0,
              c_acc, c_drafted, ppl_val, c_kld_mean, (unsigned long long)id_hash, now_ms() - tc0);
      fflush(stdout);
      fflush(stderr);
      free(c_out);
      if (gpu) gpu_trace_close();
      env_txn_restore(&tx);
      ie_env_epoch++;
    }
    fprintf(stderr, "\n=== SUITE COMPLETE: %u cases in %.2f s ===\n", n_suite_cases, (now_ms() - t_suite0) / 1e3);
    suite_cases_free(suite_cases, n_suite_cases);
    suite_tok_free(&suite_tcache);
    free(tbuf);
#ifdef IE_RUN_VISION
    if (vembs) {
      for (uint32_t k = 0; k < n_imgs; k++) vision_emb_free(&vembs[k]);
      free(vembs);
    }
    free(gimgs);
    vision_close(vc);
#else
    (void)n_imgs, (void)gimgs, (void)img_pad_override;
#endif
    b->close(b);
    free(logits), free(out), free(prompt), free(sp.idx), free(sp.pr), free(sp.cv), free(sp.ci);
    graph_free(&gr);
    model_free(&m);
    gguf_close(&g);
    return 0;
  }
  uint32_t start = 0, hrow = 0;
  if (use_pf) { /* the prompt in chunks (prefill), then one token per step */
    ppl_acc pa = {.on = ppl, .first = ppl_first};
    if ((kld_save || kld_base) && !ppl) ie_die("--kld-save / --kld: with --ppl");
    if (kld_save && kld_base) ie_die("--kld-save and --kld: one of them");
    /* the reference file: "KLD1", vocab, first, prompt tokens, FNV-1a of the prompt ids, then vocab floats per
     * scored position */
    uint32_t khd[5] = {0x31444C4Bu, m.vocab, ppl_first, n_prompt, 2166136261u};
    for (uint32_t i = 0; i < n_prompt; i++)
      for (int k = 0; k < 4; k++) khd[4] = (khd[4] ^ ((prompt[i] >> (8 * k)) & 255u)) * 16777619u;
    if (kld_save) {
      if (!(pa.ksave = fopen(kld_save, "wb"))) ie_die("--kld-save: cannot write %s", kld_save);
      fwrite(khd, 4, 5, pa.ksave);
    }
    if (kld_base) {
      uint32_t h[5];
      if (!(pa.kbase = fopen(kld_base, "rb")) || fread(h, 4, 5, pa.kbase) != 5) ie_die("--kld: cannot read %s", kld_base);
      if (memcmp(h, khd, sizeof h)) ie_die("--kld: %s is of another prompt, vocab or --ppl-first", kld_base);
    }
    const double t0 = now_ms();
    const char *dfe_pf = getenv("IE_DFLASH");
    const int dfm_pf = gr.df_feat >= 0 && !(dfe_pf && dfe_pf[0] == '0');
    const int pf_mtp = (draft > 0) && (!dfm_pf || gen_dflash_auto(&m, &gr) || getenv("IE_TREE_DUMP") || getenv("IE_MTP_CAPTURE") || ie_mtp_cap_file);
    uint32_t first = prefill_at_vis(b, &gr, m.vocab, prompt, n_prompt, synth_pos, chunk, pf_mtp, &pa, &hrow, gimgs, n_imgs, m.dim);
    if (pa.ksave) fclose(pa.ksave);
    if (pa.kbase) {
      fclose(pa.kbase);
      float *s = malloc((size_t)pa.n * 4);
      double sum = 0;
      memcpy(s, pa.kl, (size_t)pa.n * 4);
      for (uint32_t i = 0; i < pa.n; i++) sum += s[i];
      for (uint32_t i = 1; i < pa.n; i++) { /* insertion sort (a few thousand positions) */
        const float v = s[i];
        uint32_t j = i;
        for (; j > 0 && s[j - 1] > v; j--) s[j] = s[j - 1];
        s[j] = v;
      }
#define KQ(f) s[(uint32_t)((f) * (pa.n - 1) + 0.5)]
      if (pa.n)
        printf("kld: %u positions, mean %.6f, median %.6f, p90 %.6f, p99 %.6f, p99.9 %.6f, max %.6f, same top token %.2f%%, "
               "ppl %.4f (reference %.4f)\n", pa.n, sum / pa.n, KQ(0.5), KQ(0.9), KQ(0.99), KQ(0.999), s[pa.n - 1],
               100.0 * pa.ktop / pa.n, exp(pa.nll / pa.n), exp(pa.knll / pa.n));
#undef KQ
      free(s);
    }
    free(pa.klp), free(pa.kref), free(pa.kl);
    if (temp > 0.0f) { /* sample the first token from the last prompt row */
      if (gpu_cands(&sp, b, &gr, hrow, 1, m.vocab, sp.cv, sp.ci)) {
        first = sample_cands(&sp, sp.cv, sp.ci, sample_k(&sp, m.vocab));
      } else {
        float *lg = malloc(gr.bufs[gr.logits].stride);
        b->read_rows(b, gr.logits, hrow, 1, lg);
        first = sample(&sp, lg, m.vocab);
        free(lg);
      }
    }
    const double pms = now_ms() - t0;
    fprintf(stderr, "prefill: %u tokens in %.1f ms, %.1f tokens/s (chunks of up to %u)\n", n_prompt, pms,
            1e3 * n_prompt / pms, chunk);
    nll = pa.nll, n_nll = pa.n;
    memcpy(out + synth_pos, prompt, n_prompt * 4);
    start = n_prompt_eff, tok = first;
    if (stop && n_prompt_eff < total && (int64_t)first == eos_v) out[n_prompt_eff] = first, total = n_prompt_eff + 1, start = total;
  }
  if (draft && start < total) {
    double gms = 0;
    uint32_t steps = 0, acc = 0, drafted = 0;
    total = spec_generate(b, &m, &gr, out, n_prompt_eff, total, draft, eos_v, stop, tok, hrow, &sp, m.vocab, &gms, &steps, &acc,
                          pmin, &drafted, NULL, NULL, stop ? &eos_v : NULL, stop ? 1u : 0u, NULL, NULL);
    const uint32_t gen = total - n_prompt_eff - 1; /* the tokens after the first */
    fprintf(stderr, "mtp: %u steps, %u drafts accepted of %u (%.1f%%), %.2f tokens per step\n", steps, acc, drafted,
            drafted ? 100.0 * acc / drafted : 0.0, steps ? (double)gen / steps : 0.0);
    if (gen) fprintf(stderr, "gpu: %u tokens in %.1f ms, %.3f ms/token, %.1f tokens/s (speculative, %u drafts)\n", gen, gms,
                     gms / gen, 1e3 * gen / gms, draft);
  }
  const double tw0 = now_ms();
  const uint32_t pw0 = start;
  for (uint32_t pos = start; !draft && pos < total; pos++) {
    double ms = 0;
    out[pos] = tok;
    if (pos + 1 == total) break; /* the last token needs no step */
    const int gk = temp > 0.0f && !df && !ppl && b->topk && sample_k(&sp, m.vocab) <= 64u && !getenv("IE_HOST_TOPK");
    const float *er_cpu = NULL;
    if (n_imgs && pos < n_prompt_eff) {
      for (uint32_t k = 0; k < n_imgs; k++)
        if (pos >= gimgs[k].pos && pos < gimgs[k].pos + gimgs[k].n_tok) {
          er_cpu = gimgs[k].embd + (size_t)(pos - gimgs[k].pos) * m.dim;
          break;
        }
    }
    b->ext_rows = er_cpu ? &er_cpu : NULL;
    uint32_t next = b->step(b, tok, pos, (df || ppl || (temp > 0.0f && !gk)) ? logits : NULL, &ms);
    b->ext_rows = NULL;
    if (temp > 0.0f && pos + 1 >= n_prompt_eff) {
      if (gk && gpu_cands(&sp, b, &gr, 0, 1, m.vocab, sp.cv, sp.ci)) next = sample_cands(&sp, sp.cv, sp.ci, sample_k(&sp, m.vocab));
      else {
        if (gk) b->read_rows(b, gr.logits, 0, 1, logits);
        next = sample(&sp, logits, m.vocab);
      }
    }
    if (ppl && pos >= ppl_first && pos + 1 < n_prompt_eff) { /* -log p(prompt[pos + 1]) */
      double mx = logits[0], z = 0;
      for (uint32_t i = 1; i < m.vocab; i++) mx = logits[i] > mx ? logits[i] : mx;
      for (uint32_t i = 0; i < m.vocab; i++) z += exp((double)logits[i] - mx);
      nll += mx + log(z) - logits[prompt[pos + 1 - synth_pos]];
      n_nll++;
    }
    ms_sum += ms;
    if (pos >= 1) ms_gen += ms, n_timed++; /* skip the first (warm-up) step */
    if (df) {
      fprintf(df, "%u %u", pos, tok);
      for (uint32_t i = 0; i < m.vocab; i++) fprintf(df, " %.9g", logits[i]);
      fprintf(df, "\n");
    }
    tok = pos + 1 < n_prompt_eff ? prompt[pos + 1 - synth_pos] : next;
    if (stop && pos + 1 >= n_prompt_eff && (int64_t)tok == eos_v) { /* keep the eos token, then end */
      out[pos + 1] = tok;
      total = pos + 2;
      break;
    }
  }
  if (df) fclose(df);
  if (!draft && total > pw0 + 1) /* the host's view: the launches, the wait for the GPU and the read of each token (and sampling) */
    fprintf(stderr, "wall: %.3f ms/token%s\n", (now_ms() - tw0) / (total - pw0 - 1), temp > 0.0f ? " with sampling" : "");

  printf("ids:");
  for (uint32_t i = synth_pos; i < total; i++) printf(" %u", out[i]);
  printf("\ntext: ");
  for (uint32_t i = synth_pos; i < total; i++) {
    uint32_t len;
    char *s = model_detok(&m, out[i], &len);
    fwrite(s, 1, len, stdout);
    free(s);
  }
  printf("\n");
  if (n_timed) {
    double per = ms_gen / n_timed;
    fprintf(stderr, "%s: %u steps, %.3f ms/token, %.1f tokens/s, weights read %.2f MB/token, %.2f GB/s\n", be,
            n_timed, per, 1e3 / per, gr.weight_bytes_per_token / 1e6, gr.weight_bytes_per_token / (per * 1e6));
  }
  if (ppl && n_nll)
    printf("ppl: %u tokens scored, mean nll %.6f, perplexity %.4f\n", n_nll, nll / n_nll, exp(nll / n_nll));
  (void)ms_sum;
  free(tbuf);
#ifdef IE_RUN_VISION
  if (vembs) {
    for (uint32_t k = 0; k < n_imgs; k++) vision_emb_free(&vembs[k]);
    free(vembs);
  }
  free(gimgs);
  vision_close(vc);
#else
  (void)n_imgs, (void)gimgs, (void)img_pad_override;
#endif
  b->close(b);
  free(logits), free(out), free(prompt), free(sp.idx), free(sp.pr), free(sp.cv), free(sp.ci);
  graph_free(&gr);
  model_free(&m);
  gguf_close(&g);
  return 0;
}
