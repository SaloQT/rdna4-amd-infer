#!/usr/bin/env python3
"""Write a tiny random Ternary-Bonsai-style qwen35 model as GGUF v3: Q2_0
(GGUF type 42) ternary matrices, and in the "hadamard" variant the
prism.hadamard metadata of a Hadamard-folded checkpoint. Both the engine and
stock llama.cpp (qwen35 + prism.hadamard support) load the same file, so
their CPU logits can be compared in seconds.

Shape (every Q2_0 width is a multiple of 256, as the engine's raw path needs):
  4 layers: 3 Gated DeltaNet layers, then 1 full-attention layer
  (full_attention_interval 4); dim 256, FFN 512, vocab 320 (GPT2 byte-level).
  GDN: ssm.group_count (nk) 2, ssm.time_step_rank (nv) 6, state 128, conv 4.
       nv / nk = 3 != nk, so the tiled -> grouped permutation of the ssm_out
       input differs from its inverse and a swapped direction shows up.
  Attention: 3 heads, 1 KV head, head dim 256 (attn_q is [q | gate] per
       head), partial RoPE over 64 dims, sections [11, 11, 10, 0].
  Rotated input widths: 256 (dim), 512 (FFN), 768 (attn_output and ssm_out,
       which share one sign vector as in the 27B model).

Q2_0 matrices (token_embd, output, attn_q/k/v/output, attn_qkv, attn_gate,
ssm_out, ffn_gate/up/down): codes 0, 1, 2 (-1, 0, +1) and one f16 scale per
128 weights, stored in both of its 64-weight blocks. Norms, ssm_conv1d, ssm_a,
ssm_dt.bias, ssm_alpha and ssm_beta are F32.

Variants:
  plain     no prism.hadamard keys: the Q2_0 path alone.
  hadamard  prism.hadamard version 1 (separate output.weight), block 128,
            explicit +-1 signs per width, weight_names = every rotated matrix
            (not ssm_alpha / ssm_beta), inverse_weight_names = token_embd,
            gdn_v_grouped = true. The matrices are random, so they are the
            folded W_f = W D H as written; with gdn_v_grouped the ssm_out
            columns are read in grouped V-head order, while every other GDN
            tensor is in the stock tiled order, as the converter writes them.
Both variants hold the same tensors for a given seed.

usage: make_tiny_bonsai_gguf.py [OUT_DIR] [--variant plain|hadamard|both] [--seed N]
       writes OUT_DIR/tiny-bonsai-plain.gguf and/or OUT_DIR/tiny-bonsai-hadamard.gguf
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from make_tiny_gguf import ALIGN, GGML_F32, T_ARR, T_BOOL, T_F32, T_I32, T_STR, T_U32, f32, gpt2_vocab, write_gguf  # noqa: E402

GGML_Q2_0 = 42
ARCH = "qwen35"
HADAMARD_BLOCK = 128


def q2_0(rng, rows, cols, scale):
    """Random ternary Q2_0 matrix (cols % 256 == 0). A block is f16 d, then 16
    bytes of 2-bit codes: weight j in bits 2 (j % 4) of byte j / 4, value
    (code - 1) d. One scale per 128 weights, repeated in both 64-blocks."""
    assert cols % 256 == 0
    nb = cols // 64
    codes = rng.choice(np.array([0, 1, 2], dtype=np.uint8), size=(rows, nb, 64), p=[0.3, 0.4, 0.3])
    d = np.repeat((rng.uniform(0.7, 1.3, size=(rows, cols // 128)) * scale).astype("<f2"), 2, axis=1)
    c = codes.reshape(rows, nb, 16, 4)
    blk = np.zeros((rows, nb, 18), dtype=np.uint8)
    blk[:, :, 0:2] = d.view(np.uint8).reshape(rows, nb, 2)
    blk[:, :, 2:] = c[..., 0] | (c[..., 1] << 2) | (c[..., 2] << 4) | (c[..., 3] << 6)
    return blk.tobytes()


def make(path, variant, seed, n_layer=4, interval=4, dim=256, ffn=512, n_head=3, n_kv=1, hd=256, n_rot=64,
         nk=2, nv=6, sd=128, d_conv=4, vocab=320, ctx=256):
    rng = np.random.default_rng(seed)
    qd, kvd, inner = n_head * hd, n_kv * hd, nv * sd
    conv_dim = 2 * nk * sd + inner
    a = ARCH
    kvs = [
        ("general.architecture", T_STR, a),
        ("general.name", T_STR, "tiny-bonsai-" + variant),
        ("general.alignment", T_U32, ALIGN),
        (a + ".block_count", T_U32, n_layer),
        (a + ".context_length", T_U32, ctx),
        (a + ".embedding_length", T_U32, dim),
        (a + ".feed_forward_length", T_U32, ffn),
        (a + ".attention.head_count", T_U32, n_head),
        (a + ".attention.head_count_kv", T_U32, n_kv),
        (a + ".attention.key_length", T_U32, hd),
        (a + ".attention.value_length", T_U32, hd),
        (a + ".attention.layer_norm_rms_epsilon", T_F32, 1e-6),
        (a + ".rope.freq_base", T_F32, 10000000.0),
        (a + ".rope.dimension_count", T_U32, n_rot),
        (a + ".rope.dimension_sections", T_ARR, (T_I32, [11, 11, 10, 0])),
        (a + ".ssm.conv_kernel", T_U32, d_conv),
        (a + ".ssm.state_size", T_U32, sd),
        (a + ".ssm.group_count", T_U32, nk),
        (a + ".ssm.time_step_rank", T_U32, nv),
        (a + ".ssm.inner_size", T_U32, inner),
        (a + ".full_attention_interval", T_U32, interval),
        ("tokenizer.ggml.model", T_STR, "gpt2"),
        ("tokenizer.ggml.pre", T_STR, "qwen35"),
        ("tokenizer.ggml.tokens", T_ARR, (T_STR, gpt2_vocab(vocab))),
        ("tokenizer.ggml.token_type", T_ARR, (T_I32, [1] * vocab)),
        ("tokenizer.ggml.merges", T_ARR, (T_STR, ["Ġ t", "h e"])),
    ]

    # scale of a random ternary matrix with K inputs (E[w^2] = 0.6 d^2): outputs of rms ~c for unit-rms inputs
    sc = lambda k, c=1.0: c / np.sqrt(0.6 * k)
    norm = lambda n: f32(1 + 0.1 * rng.standard_normal(n))
    Q = GGML_Q2_0
    T = [("token_embd.weight", [dim, vocab], Q, q2_0(rng, vocab, dim, 1.0)),
         ("output_norm.weight", [dim], GGML_F32, norm(dim)),
         ("output.weight", [dim, vocab], Q, q2_0(rng, vocab, dim, sc(dim, 3.0)))]
    rotated = []
    for l in range(n_layer):
        p = "blk.%d." % l
        T.append((p + "attn_norm.weight", [dim], GGML_F32, norm(dim)))
        T.append((p + "post_attention_norm.weight", [dim], GGML_F32, norm(dim)))
        if (l + 1) % interval != 0:  # Gated DeltaNet
            T.append((p + "attn_qkv.weight", [dim, conv_dim], Q, q2_0(rng, conv_dim, dim, sc(dim))))
            T.append((p + "attn_gate.weight", [dim, inner], Q, q2_0(rng, inner, dim, sc(dim))))
            T.append((p + "ssm_beta.weight", [dim, nv], GGML_F32, f32(rng.standard_normal((nv, dim)) / np.sqrt(dim))))
            T.append((p + "ssm_alpha.weight", [dim, nv], GGML_F32, f32(rng.standard_normal((nv, dim)) / np.sqrt(dim))))
            T.append((p + "ssm_conv1d.weight", [d_conv, conv_dim], GGML_F32,
                      f32(0.3 * rng.standard_normal((conv_dim, d_conv)))))
            T.append((p + "ssm_dt.bias", [nv], GGML_F32, f32(rng.uniform(-1.0, 1.0, nv))))
            T.append((p + "ssm_a", [nv], GGML_F32, f32(-np.exp(rng.uniform(-1.0, 1.0, nv)))))
            T.append((p + "ssm_norm.weight", [sd], GGML_F32, norm(sd)))
            # the hadamard variant reads these columns in grouped V-head order (gdn_v_grouped)
            T.append((p + "ssm_out.weight", [inner, dim], Q, q2_0(rng, dim, inner, sc(inner, 0.5))))
            rotated += [p + "attn_qkv.weight", p + "attn_gate.weight", p + "ssm_out.weight"]
        else:  # full attention
            T.append((p + "attn_q_norm.weight", [hd], GGML_F32, norm(hd)))
            T.append((p + "attn_k_norm.weight", [hd], GGML_F32, norm(hd)))
            T.append((p + "attn_q.weight", [dim, 2 * qd], Q, q2_0(rng, 2 * qd, dim, sc(dim))))
            T.append((p + "attn_k.weight", [dim, kvd], Q, q2_0(rng, kvd, dim, sc(dim))))
            T.append((p + "attn_v.weight", [dim, kvd], Q, q2_0(rng, kvd, dim, sc(dim))))
            T.append((p + "attn_output.weight", [qd, dim], Q, q2_0(rng, dim, qd, sc(qd, 0.5))))
            rotated += [p + "attn_q.weight", p + "attn_k.weight", p + "attn_v.weight", p + "attn_output.weight"]
        T.append((p + "ffn_gate.weight", [dim, ffn], Q, q2_0(rng, ffn, dim, sc(dim))))
        T.append((p + "ffn_up.weight", [dim, ffn], Q, q2_0(rng, ffn, dim, sc(dim))))
        T.append((p + "ffn_down.weight", [ffn, dim], Q, q2_0(rng, dim, ffn, sc(ffn, 0.5))))
        rotated += [p + "ffn_gate.weight", p + "ffn_up.weight", p + "ffn_down.weight"]
    rotated.append("output.weight")

    if variant == "hadamard":
        # one +-1 vector per rotated input width (ne[0]), token_embd's width included; ascending as the converter writes them
        ne0 = {name: ne[0] for name, ne, _, _ in T}
        widths = sorted({ne0[n] for n in rotated} | {ne0["token_embd.weight"]})
        assert all(w % HADAMARD_BLOCK == 0 for w in widths)
        srng = np.random.default_rng(seed + 7919)  # its own stream: both variants keep the same tensors
        signs = [int(v) for w in widths for v in srng.choice(np.array([-1, 1]), size=w)]
        h = "prism.hadamard."
        kvs += [(h + "version", T_U32, 1),
                (h + "block_size", T_U32, HADAMARD_BLOCK),
                (h + "transform", T_STR, "normalized-sylvester-walsh-hadamard"),
                (h + "axis", T_STR, "input-last-dimension"),
                (h + "sign_mode", T_STR, "explicit"),
                (h + "weight_names", T_ARR, (T_STR, rotated)),
                (h + "sign_widths", T_ARR, (T_I32, widths)),
                (h + "sign_values", T_ARR, (T_I32, signs)),
                (h + "inverse_weight_names", T_ARR, (T_STR, ["token_embd.weight"])),
                (h + "gdn_v_grouped", T_BOOL, True)]
    write_gguf(path, kvs, T)
    print("wrote %s (%s: %d tensors, %d rotated)" % (path, variant, len(T), len(rotated) if variant == "hadamard" else 0))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out", nargs="?", default="build")
    ap.add_argument("--variant", choices=["plain", "hadamard", "both"], default="both")
    ap.add_argument("--seed", type=int, default=11)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    for v in (["plain", "hadamard"] if args.variant == "both" else [args.variant]):
        make(os.path.join(args.out, "tiny-bonsai-%s.gguf" % v), v, args.seed)


if __name__ == "__main__":
    main()
