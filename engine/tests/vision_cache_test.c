/* vision_cache_test.c -- borrowed cache embeddings stay alive while a request uses them. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <pthread.h>

#include "../src/vision.c"

static void insert_ent(vision_ctx *vc, uint64_t h, float *src) {
  vision_emb tmp = {.embd = src, .n_tok = 1, .nx = 1, .ny = 1, .proj_dim = 4};
  vis_cache_insert(vc, h, 16, &tmp);
}

int main(void) {
  vision_ctx *vc = calloc(1, sizeof *vc);
  if (!vc) return 2;
  pthread_mutex_init(&vc->cache_mu, NULL);
  float src[4] = {1.0f, 2.0f, 3.0f, 4.0f};

  for (uint64_t h = 1; h <= VIS_CACHE_N; h++) insert_ent(vc, h, src);

  vision_emb hit = {0}, again = {0};
  if (!vis_cache_lookup(vc, 1, 16, &hit)) {
    fprintf(stderr, "vision_cache_test: the first lookup missed\n");
    return 1;
  }

  /* One multi-image request can hold this hit while encoding eight other images.
   * The borrowed entry must not be evicted and freed underneath it. */
  for (uint64_t h = VIS_CACHE_N + 1u; h <= 2u * VIS_CACHE_N; h++) insert_ent(vc, h, src);
  if (!vis_cache_lookup(vc, 1, 16, &again) || again.embd != hit.embd || hit.embd[3] != 4.0f) {
    fprintf(stderr, "vision_cache_test: a borrowed cache entry was evicted\n");
    return 1;
  }
  vision_emb_free(&hit);
  vision_emb_free(&again);

  /* Releasing both borrows makes the entry evictable again (the hit lookup made it
   * the most recently used entry, so a full cache cycle is needed). */
  for (uint64_t h = 2u * VIS_CACHE_N + 1u; h <= 3u * VIS_CACHE_N; h++) insert_ent(vc, h, src);
  vision_emb after = {0};
  if (vis_cache_lookup(vc, 1, 16, &after)) {
    fprintf(stderr, "vision_cache_test: a released cache entry stayed pinned\n");
    vision_emb_free(&after);
    return 1;
  }

  for (int i = 0; i < VIS_CACHE_N; i++) free(vc->cache[i].embd);
  pthread_mutex_destroy(&vc->cache_mu);
  free(vc);
  printf("vision_cache_test: passed\n");
  return 0;
}
