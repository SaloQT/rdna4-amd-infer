/* reasoning_budget_test.c -- the Inkling-2 two-step reasoning budget
 * (sampler.reasoning_*): a natural <|end_message|> disarms it, so a tool call
 * or answer that follows is not cut by a forced token; a budget that ran out
 * forces <|end_message|> and then <|content_text|>. Built by build-win.sh test
 * and, on Linux, by `make test`. */
#include <stdio.h>
#include <string.h>

#include "../src/gen.h"

static int fails;
#define CHECK(c, msg)                                     \
  do {                                                    \
    if (!(c)) fprintf(stderr, "FAIL %s\n", msg), fails++; \
    else printf("ok   %s\n", msg);                        \
  } while (0)

/* end_message 9 (forced as reasoning_end_plus_one - 1), content_text 10. */
static sampler mk(uint32_t left) {
  sampler sp;
  memset(&sp, 0, sizeof sp);
  sp.temp = 1e-4f, sp.top_p = 1.0f, sp.top_k = 4, sp.rng = 1;
  sp.reasoning_left = left;
  sp.reasoning_end_plus_one = 10;
  sp.reasoning_next_plus_one = 11;
  return sp;
}

int main(void) {
  /* 1: the model ends thinking by itself while the budget has tokens left. */
  sampler sp = mk(450);
  for (int i = 0; i < 100; i++) ie_commit_output_token(&sp, 1);
  ie_commit_output_token(&sp, 9); /* natural <|end_message|> */
  CHECK(!sp.reasoning_limited, "a natural end is not reported as limited");
  CHECK(sp.reasoning_end_plus_one == 0 && sp.reasoning_next_plus_one == 0, "a natural end disarms the budget");
  for (int i = 0; i < 600; i++) ie_commit_output_token(&sp, 2); /* a long tool call */
  CHECK(sp.reasoning_end_plus_one == 0, "a following tool call is not cut by a forced token");
  CHECK(!sp.reasoning_limited, "no limited flag after the tool call");

  /* 2: the budget ran out: force <|end_message|>, then <|content_text|>. */
  sp = mk(5);
  for (int i = 0; i < 5; i++) ie_commit_output_token(&sp, 1);
  CHECK(sp.reasoning_left == 0, "the budget runs down");
  ie_commit_output_token(&sp, 9); /* the forced <|end_message|> */
  CHECK(sp.reasoning_limited, "the forced close is reported as limited");
  CHECK(sp.reasoning_end_plus_one == 11 && sp.reasoning_next_plus_one == 0, "content_text is forced next");
  ie_commit_output_token(&sp, 10); /* <|content_text|> */
  CHECK(sp.reasoning_end_plus_one == 0 && sp.reasoning_next_plus_one == 0, "the two-step force ends after content_text");

  printf(fails ? "reasoning_budget_test: %d FAILED\n" : "reasoning_budget_test: all passed\n", fails);
  return fails ? 1 : 0;
}
