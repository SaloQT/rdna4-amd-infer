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
          "  --mmproj FILE --image FILE [--image-pad-id ID]: vision input (expands each image_pad token in --tokens)\n");
  exit(2);
}

int main(int argc, char **argv) {
  const char *mtp_path = NULL, *df_path = NULL, *ds_path = NULL;
  uint32_t draft = DRAFT_AUTO, chunk = 0, top_k = 0; /* chunk 0: by the model (flint 512, else 256) */
  float temp = 0.0f, top_p = 1.0f, pmin = 0.6f;
  uint64_t seed = 1;
  const char *path = NULL, *be = "cpu", *toks = "1", *dump = NULL, *hsaco = "build/ie_kernels.hsaco", *tfile = NULL;
  const char *kld_save = NULL, *kld_base = NULL;
  const char *mmproj_path = NULL;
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
  gguf_file g2;
  if (draft == DRAFT_AUTO) /* no --draft: drafts if there is a head, on the GPU, when generating */
    draft = !strcmp(be, "gpu") && !ppl && !dump && n_gen > 0 && (mtp_path || gguf_has_mtp(&g) || df_path || ds_path) ? MTP_DRAFT_DEFAULT : 0u;
  if (draft) {
    if (draft > MTP_DRAFT_MAX || ppl || dump || strcmp(be, "gpu")) ie_die("--draft: 1 to 8, GPU only, not with --ppl or --dump-logits");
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
  if (!chunk) chunk = m.arch == ARCH_QWEN4 ? (ppl ? 2048u : 4096u) : m.arch == ARCH_INKLING2 ? 1024u : 512u;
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
  if (!ppl) graph_cap_logits(&gr); /* 16 rows of logits, not one per prompt chunk token (--ppl reads every row) */
  if (gpu) graph_cap_exp_gu(&gr, &m);
  plan_arena(&gr, 1);

  backend *b = NULL;
  if (!strcmp(be, "cpu")) b = cpu_open(&m, &gr);
  else if (!strcmp(be, "gpu")) b = gpu_open(&m, &gr, hsaco);
  else usage();
  if (synth_pos && b->synth_kv_seed) b->synth_kv_seed(b, synth_pos);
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
  if (temp > 0.0f && (ppl || dump)) ie_die("--temp: not with --ppl or --dump-logits");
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
    uint32_t first = prefill_at_vis(b, &gr, m.vocab, prompt, n_prompt, synth_pos, chunk, draft > 0, &pa, &hrow, gimgs, n_imgs, m.dim);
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
