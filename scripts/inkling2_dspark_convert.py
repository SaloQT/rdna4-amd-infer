#!/usr/bin/env python3
"""Convert Inkling-2-Mini's DSpark drafter to the GGUF that ie-serve --dspark loads.

usage: python scripts/inkling2_dspark_convert.py mtp.safetensors config.json OUT.gguf
           [--type Q4_K|Q8_0] [--ggml-dir DIR] [--threads N]

mtp.safetensors and config.json are files of https://huggingface.co/thinkingmachines/Inkling-2-Mini.
--type     Q4_K (default) or Q8_0 for the projection matrices. markov.w1 is always Q8_0 (the engine's recurrent
           input kernel reads packed Q8 rows). Norms, biases, fuse_weight (as stored, no softmax) and mask_embed
           are F32. The 201,024 padded vocabulary rows are kept.
--ggml-dir folder of a llama.cpp release with ggml-base.dll / libggml-base.so (see inkling2_requant.py).
"""
import argparse
import ctypes
import json
import os
import struct
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import gguf_lite  # noqa: E402
import inkling2_requant as rq  # noqa: E402

F32, Q8_0, Q4_K = 0, 8, 12
BLOCK = {Q8_0: (32, 34), Q4_K: (256, 144)}  # weights per block, bytes per block
TYPE_IDS = {"Q4_K": Q4_K, "Q8_0": Q8_0}

# (safetensors name, GGUF name, kind): kind f32 = stored as F32, proj = --type, w1 = Q8_0; in the GGUF's tensor order
LAYER = [
    ("dflare_norm.weight", "dflare_norm.weight", "f32"),
    ("input_layernorm.weight", "attn_norm.weight", "f32"),
    ("mlp.down_proj.weight", "ffn_down.weight", "proj"),
    ("mlp.gate_proj.weight", "ffn_gate.weight", "proj"),
    ("mlp.up_proj.weight", "ffn_up.weight", "proj"),
    ("post_attention_layernorm.weight", "ffn_norm.weight", "f32"),
    ("self_attn.k_norm.weight", "attn_k_norm.weight", "f32"),
    ("self_attn.k_norm_ctx.weight", "attn_k_ctx_norm.weight", "f32"),
    ("self_attn.k_proj.weight", "attn_k.weight", "proj"),
    ("self_attn.k_proj_ctx.weight", "attn_k_ctx.weight", "proj"),
    ("self_attn.o_proj.weight", "attn_output.weight", "proj"),
    ("self_attn.q_norm.weight", "attn_q_norm.weight", "f32"),
    ("self_attn.q_proj.weight", "attn_q.weight", "proj"),
    ("self_attn.v_proj.weight", "attn_v.weight", "proj"),
    ("self_attn.v_proj_ctx.weight", "attn_v_ctx.weight", "proj"),
]
HEAD = [
    ("markov_head.dflare_norm.weight", "markov.dflare_norm.weight", "f32"),
    ("markov_head.hidden_out.bias", "markov.hidden_out.bias", "f32"),
    ("markov_head.hidden_out.weight", "markov.hidden_out.weight", "proj"),
    ("markov_head.markov_w1.weight", "markov.w1.weight", "w1"),
    ("markov_head.rnn_proj.bias", "markov.rnn_proj.bias", "f32"),
    ("markov_head.rnn_proj.weight", "markov.rnn_proj.weight", "proj"),
    ("mask_embed", "mask_embed", "f32"),
    ("norm.weight", "output_norm.weight", "f32"),
]


def plan_for(n_layers):
    p = [("fuse_weight", "fuse_weight", "f32")]
    for i in range(n_layers):
        p += [("layers.%d.%s" % (i, s), "blk.%d.%s" % (i, g), k) for s, g, k in LAYER]
    return p + HEAD


def read_header(f):
    (n,) = struct.unpack("<Q", f.read(8))
    h = json.loads(f.read(n))
    h.pop("__metadata__", None)
    return h, 8 + n


def load_f32(f, h, base, name):
    """A BF16 tensor as float32 (exact) with the shape stored in the file."""
    e = h[name]
    if e["dtype"] != "BF16":
        raise SystemExit("%s: dtype %s, expected BF16" % (name, e["dtype"]))
    a, b = e["data_offsets"]
    f.seek(base + a)
    u = np.frombuffer(f.read(b - a), np.uint16).astype(np.uint32) << 16
    return u.view(np.float32).reshape(e["shape"])


def quantize(q, ty, w, threads):
    rows, cols = w.shape
    bs, tb = BLOCK[ty]
    if cols % bs:
        raise SystemExit("%d columns are not a multiple of %d" % (cols, bs))
    rb = cols // bs * tb
    out = bytearray(rows * rb)
    view = (ctypes.c_uint8 * len(out)).from_buffer(out)
    base = ctypes.addressof(view)
    step = max(1, (16 << 20) // (cols * 4))

    def part(r0):
        nr = min(step, rows - r0)
        src = np.ascontiguousarray(w[r0:r0 + nr])
        n = q(ty, src.ctypes.data, base + r0 * rb, 0, nr, cols, None)
        if n != nr * rb:
            raise SystemExit("ggml_quantize_chunk wrote %d bytes, expected %d" % (n, nr * rb))

    with ThreadPoolExecutor(threads) as ex:
        list(ex.map(part, range(0, rows, step)))
    del view
    return bytes(out)


def kv_blob(c, t):
    """The metadata of the engine's `dspark` GGUF from mtp_config (c) and text_config (t)."""
    S, U, I32, FL, B, A = (gguf_lite.STR, gguf_lite.U32, gguf_lite.I32, gguf_lite.F32, gguf_lite.BOOL, gguf_lite.ARR)
    e = gguf_lite.enc_value
    ent = [
        ("general.architecture", S, e(S, "dspark")),
        ("general.type", S, e(S, "model")),
        ("general.name", S, e(S, "Inkling-2-Mini-DSpark")),
        ("general.basename", S, e(S, "Inkling-2-Mini")),
        ("general.source.url", S, e(S, "https://huggingface.co/thinkingmachines/Inkling-2-Mini")),
        ("general.alignment", U, e(U, 32)),
        ("general.quantization_version", U, e(U, 2)),
        ("dspark.block_count", U, e(U, c["num_hidden_layers"])),
        ("dspark.context_length", U, e(U, c["max_position_embeddings"])),
        ("dspark.embedding_length", U, e(U, c["hidden_size"])),
        ("dspark.feed_forward_length", U, e(U, c["intermediate_size"])),
        ("dspark.attention.head_count", U, e(U, c["num_attention_heads"])),
        ("dspark.attention.head_count_kv", U, e(U, c["num_key_value_heads"])),
        ("dspark.attention.key_length", U, e(U, c["head_dim"])),
        ("dspark.attention.value_length", U, e(U, c["head_dim"])),
        ("dspark.attention.layer_norm_rms_epsilon", FL, e(FL, c["rms_norm_eps"])),
        ("dspark.attention.causal", B, e(B, False)),  # attention inside a block of drafts is not causal
        ("dspark.attention.sliding_window", U, e(U, c["sliding_window_size"])),
        ("dspark.attention.local_layer_ids", A, gguf_lite.enc_array(I32, c["local_layer_ids"])),
        ("dspark.rope.freq_base", FL, e(FL, c["rope_theta"])),
        ("dspark.block_size", U, e(U, c["block_size"])),
        ("dspark.markov_rank", U, e(U, c["markov_rank"])),
        ("dspark.markov_head_type", S, e(S, c["markov_head_type"])),
        ("dspark.target_layers", A, gguf_lite.enc_array(I32, c["target_layer_ids"])),
        ("dspark.vocab_size", U, e(U, t["vocab_size"])),
        ("dspark.vocab_size_unpadded", U, e(U, t["unpadded_vocab_size"])),
        ("dspark.final_logit_softcapping", FL, e(FL, t["final_logit_softcapping"])),
    ]
    return gguf_lite.build_kv_blob(ent)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("safetensors")
    ap.add_argument("config")
    ap.add_argument("out")
    ap.add_argument("--type", choices=sorted(TYPE_IDS), default="Q4_K")
    ap.add_argument("--ggml-dir", metavar="DIR", default=rq.GGML_DIR)
    ap.add_argument("--threads", type=int, default=min(12, os.cpu_count() or 4))
    a = ap.parse_args()

    cfg = json.load(open(a.config, encoding="utf-8"))
    c, t = cfg["mtp_config"], cfg["text_config"]
    plan = plan_for(c["num_hidden_layers"])
    q, _ = rq.load_ggml(a.ggml_dir)
    f = open(a.safetensors, "rb")
    h, base = read_header(f)
    want = {s for s, _, _ in plan}
    if set(h) != want:
        raise SystemExit("%s: missing %s, unexpected %s" % (a.safetensors, sorted(want - set(h)), sorted(set(h) - want)))

    proj = TYPE_IDS[a.type]
    infos = []
    for s, g, kind in plan:
        shape = h[s]["shape"]
        ty = F32 if kind == "f32" else Q8_0 if kind == "w1" else proj
        n = 1
        for d in shape:
            n *= d
        nbytes = n * 4 if ty == F32 else n // BLOCK[ty][0] * BLOCK[ty][1]
        infos.append((g, list(reversed(shape)), ty, nbytes))
    part = a.out + ".part"
    w = gguf_lite.StreamWriter(part, kv_blob(c, t), infos, align=32)
    t0 = time.time()
    for (s, g, kind), (_, _, ty, _) in zip(plan, infos):
        x = load_f32(f, h, base, s)
        w.put(x.tobytes() if ty == F32 else quantize(q, ty, x, a.threads))
    w.close()
    f.close()
    os.replace(part, a.out)
    print("wrote %s (%.1f MB, %s projections) in %.0f s" % (a.out, os.path.getsize(a.out) / 1e6, a.type, time.time() - t0))


if __name__ == "__main__":
    main()
