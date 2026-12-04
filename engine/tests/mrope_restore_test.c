/* mrope_restore_test.c -- text RoPE rows are canonical again after a vision request. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../src/gen.c"

#define TEST_NCTX 16u
#define TEST_H2 4u

typedef struct {
  backend base;
  const graph *g;
} fake_backend;

/* The CPU backend stores its active RoPE table in graph.rope_cos/sin itself. */
static void fake_set_rope(backend *bk, uint32_t pos0, uint32_t n, const float *cos_tab, const float *sin_tab) {
  fake_backend *f = (fake_backend *)bk;
  memcpy(f->g->rope_cos + (size_t)pos0 * TEST_H2, cos_tab, (size_t)n * TEST_H2 * 4u);
  memcpy(f->g->rope_sin + (size_t)pos0 * TEST_H2, sin_tab, (size_t)n * TEST_H2 * 4u);
}

int main(void) {
  model m = {0};
  graph g = {0};
  fake_backend f = {0};
  gen_ctx c = {0};
  gen_params p = {0};

  m.n_rot = 2u * TEST_H2;
  m.rope_base = 10000.0f;
  m.arch = ARCH_QWEN35;
  m.mrope_sec[0] = 2u, m.mrope_sec[1] = 1u, m.mrope_sec[2] = 1u;
  g.n_ctx = TEST_NCTX;
  g.rope_cos = calloc(TEST_NCTX * TEST_H2, 4u);
  g.rope_sin = calloc(TEST_NCTX * TEST_H2, 4u);
  if (!g.rope_cos || !g.rope_sin) return 2;
  for (uint32_t pos = 0; pos < TEST_NCTX; pos++)
    for (uint32_t i = 0; i < TEST_H2; i++) {
      const double th = (double)pos * pow(10000.0, -2.0 * (double)i / (double)m.n_rot);
      g.rope_cos[pos * TEST_H2 + i] = (float)cos(th);
      g.rope_sin[pos * TEST_H2 + i] = (float)sin(th);
    }

  float *want_cos = malloc(TEST_NCTX * TEST_H2 * 4u), *want_sin = malloc(TEST_NCTX * TEST_H2 * 4u);
  if (!want_cos || !want_sin) return 2;
  memcpy(want_cos, g.rope_cos, TEST_NCTX * TEST_H2 * 4u);
  memcpy(want_sin, g.rope_sin, TEST_NCTX * TEST_H2 * 4u);

  f.base.set_rope = fake_set_rope;
  f.g = &g;
  c.b = &f.base, c.m = &m, c.g = &g;

  float emb[16] = {0};
  gen_img im = {1, 4, 2, 2, 123, emb};
  p.imgs = &im, p.n_imgs = 1, p.max_new = 1;
  gen_setup_mrope(&c, &p, 6);
  if (!memcmp(want_cos, g.rope_cos, TEST_NCTX * TEST_H2 * 4u) &&
      !memcmp(want_sin, g.rope_sin, TEST_NCTX * TEST_H2 * 4u)) {
    fprintf(stderr, "mrope_restore_test: the image range did not customize RoPE\n");
    return 1;
  }

  p.imgs = NULL, p.n_imgs = 0;
  gen_setup_mrope(&c, &p, 6);
  if (memcmp(want_cos, g.rope_cos, TEST_NCTX * TEST_H2 * 4u) ||
      memcmp(want_sin, g.rope_sin, TEST_NCTX * TEST_H2 * 4u)) {
    fprintf(stderr, "mrope_restore_test: image RoPE rows survived into a text-only request\n");
    return 1;
  }

  free(want_cos), free(want_sin), free(g.rope_cos), free(g.rope_sin);
  printf("mrope_restore_test: passed\n");
  return 0;
}
