"""Compare ie-run --dump-logits output with a llama-server /completion on the same token prefixes.

usage: python cmp_llama_logprobs.py ENGINE.logits PORT TOKEN,TOKEN,... [TOPN]

The engine file has one line per step: "pos token l0 l1 ...". Line i holds the logits after the first i + 1 tokens
of the token list (the prompt, then any generated tokens the engine fed back). For each prefix the server returns
the top-N log-probabilities (pre-sampling); we compare them with the engine's log-softmax at the same token ids.
A prefix whose sampled token is a partial UTF-8 byte is skipped: the server holds its probabilities back.

Example with the tiny Bonsai fixtures (tools/make_tiny_bonsai_gguf.py), llama.cpp b11556 or newer on the CPU:
  llama-server -m tiny-bonsai-hadamard.gguf --device none -ngl 0 -c 64 --port 8098
  ie-run tiny-bonsai-hadamard.gguf --backend cpu --tokens 5,200,17,42,299 --n 1 --dump-logits had.logits
  python tools/cmp_llama_logprobs.py had.logits 8098 5,200,17,42,299
(with --n 2 or more the token list also needs the generated ids the engine fed back.)
Top-1 agreement at every prefix with |dlogprob| around 0.1 or less is the expected result for these random models.
"""
import json
import math
import sys
import urllib.request


def logsoftmax(row):
    m = max(row)
    z = m + math.log(sum(math.exp(v - m) for v in row))
    return [v - z for v in row]


def main():
    path, port, toks = sys.argv[1], int(sys.argv[2]), [int(t) for t in sys.argv[3].split(",")]
    topn = int(sys.argv[4]) if len(sys.argv) > 4 else 10
    rows = []
    with open(path) as f:
        for line in f:
            parts = line.split()
            if len(parts) > 3:
                rows.append([float(x) for x in parts[2:]])
    worst = 0.0
    agree_top1 = 0
    skipped = 0
    for i, row in enumerate(rows):
        prefix = toks[: i + 1]
        if len(prefix) != i + 1:
            break
        body = json.dumps({"prompt": prefix, "n_predict": 1, "n_probs": topn, "temperature": 0, "cache_prompt": False,
                           "post_sampling_probs": False}).encode()
        req = urllib.request.Request(f"http://127.0.0.1:{port}/completion", data=body,
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=60) as r:
            res = json.load(r)
        if "completion_probabilities" not in res:
            skipped += 1 # the sampled token is a partial UTF-8 byte: the server holds its probabilities back
            continue
        cp = res["completion_probabilities"][0]
        top = cp.get("top_logprobs") or cp.get("top_probs") or []
        ls = logsoftmax(row)
        diffs = []
        for t in top:
            tid = t["id"]
            lp = t.get("logprob")
            if lp is None:
                lp = math.log(max(t["prob"], 1e-30))
            diffs.append(abs(ls[tid] - lp))
        eng_top = max(range(len(ls)), key=lambda k: ls[k])
        srv_top = top[0]["id"] if top else -1
        agree_top1 += eng_top == srv_top
        worst = max(worst, max(diffs) if diffs else 0.0)
        print(f"prefix {len(prefix)}: engine top1 {eng_top} ({ls[eng_top]:.4f}), server top1 {srv_top}, "
              f"max |dlogprob| over server top-{len(top)}: {max(diffs) if diffs else float('nan'):.5f}")
    print(f"summary: {agree_top1}/{len(rows) - skipped} top-1 agree ({skipped} prefixes skipped), worst |dlogprob| {worst:.5f}")


main()
