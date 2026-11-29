#!/usr/bin/env python3
"""Rewrite an Inkling-2-Mini DSpark drafter in Unsloth's 54-tensor format
(`general.architecture = "dflash"`) into the layout that
engine/src/model.c:model_load_dspark reads (`general.architecture = "dspark"`).

Two changes:
  * the head tensors are renamed to the names the engine expects (the 45
    `blk.N.*` tensors already match) and the `dspark.*` keys are written;
  * the BF16 weight matrices are requantized to Q8_0, because the engine's
    dspark GEMV kernels take Q8_0 / Q4_K / Q6_K matrices and would fall back
    to an f32 kind the kernels do not read. Q8_0 and F32 tensors are copied
    bit for bit.

  python engine/tools/convert_dspark_gguf.py SRC OUT

The geometry is the one in thinkingmachines/Inkling-2-Mini `config.json`
`mtp_config` (3 layers, dim 2304, ffn 9216, 24/8 heads x 128, block 8,
markov rank 256, target layers [5, 23, 41, 48], window 1024, local [0, 2]).
"""
import struct
import sys

import numpy as np

# GGUF value types
T_U8, T_I8, T_U16, T_I16, T_U32, T_I32, T_F32, T_BOOL, T_STR, T_ARR, T_U64, T_I64, T_F64 = range(13)
SCALAR_SIZE = {T_U8: 1, T_I8: 1, T_U16: 2, T_I16: 2, T_U32: 4, T_I32: 4, T_F32: 4,
               T_BOOL: 1, T_U64: 8, T_I64: 8, T_F64: 8}

GGML_F32, GGML_F16, GGML_Q8_0, GGML_BF16 = 0, 1, 8, 30

# Unsloth-format head tensor -> engine name (the blk.N.* tensors are unchanged)
RENAME = {
    "dspark_fuse.weight": "fuse_weight",
    "mask_embd.weight": "mask_embed",
    "dspark_norm.weight": "markov.dflare_norm.weight",
    "joint_proj.weight": "markov.rnn_proj.weight",
    "joint_proj.bias": "markov.rnn_proj.bias",
    "dspark_hidden_out.weight": "markov.hidden_out.weight",
    "dspark_hidden_out.bias": "markov.hidden_out.bias",
    "markov_w1.weight": "markov.w1.weight",
}

# Keys the engine's dspark loader requires (model_load_dspark).
META = [
    ("general.architecture", T_STR, "dspark"),
    ("general.name", T_STR, "Inkling-2-Mini-DSpark"),
    ("dspark.block_count", T_U32, 3),
    ("dspark.embedding_length", T_U32, 2304),
    ("dspark.feed_forward_length", T_U32, 9216),
    ("dspark.attention.head_count", T_U32, 24),
    ("dspark.attention.head_count_kv", T_U32, 8),
    ("dspark.attention.key_length", T_U32, 128),
    ("dspark.block_size", T_U32, 8),
    ("dspark.markov_rank", T_U32, 256),
    ("dspark.attention.sliding_window", T_U32, 1024),
    ("dspark.attention.local_layer_ids", T_ARR, (T_I32, [0, 2])),
    ("dspark.vocab_size", T_U32, 201024),
    ("dspark.vocab_size_unpadded", T_U32, 200058),
    ("dspark.attention.layer_norm_rms_epsilon", T_F32, 1e-6),
    ("dspark.rope.freq_base", T_F32, 1e6),
    ("dspark.final_logit_softcapping", T_F32, 30.0),
    ("dspark.target_layers", T_ARR, (T_I32, [5, 23, 41, 48])),
]


def rd(f, fmt):
    return struct.unpack("<" + fmt, f.read(struct.calcsize("<" + fmt)))[0]


def rd_str(f):
    return f.read(rd(f, "Q"))


def skip_value(f, t):
    if t in SCALAR_SIZE:
        f.seek(SCALAR_SIZE[t], 1)
    elif t == T_STR:
        f.seek(rd(f, "Q"), 1)
    elif t == T_ARR:
        et, n = rd(f, "I"), rd(f, "Q")
        for _ in range(n):
            skip_value(f, et)
    else:
        raise SystemExit("unknown GGUF value type %d" % t)


def s_str(s):
    b = s.encode()
    return struct.pack("<Q", len(b)) + b


def w_value(t, v):
    if t == T_STR:
        return s_str(v)
    if t == T_U32:
        return struct.pack("<I", v)
    if t == T_I32:
        return struct.pack("<i", v)
    if t == T_F32:
        return struct.pack("<f", v)
    if t == T_ARR:
        et, items = v
        return struct.pack("<IQ", et, len(items)) + b"".join(w_value(et, x) for x in items)
    raise SystemExit("cannot write value type %d" % t)


def n_elems(dims):
    n = 1
    for d in dims:
        n *= d
    return n


def src_bytes(ttype, dims):
    n = n_elems(dims)
    if ttype in (GGML_F32,):
        return n * 4
    if ttype in (GGML_F16, GGML_BF16):
        return n * 2
    if ttype == GGML_Q8_0:
        return n // 32 * 34
    raise SystemExit("unsupported source tensor type %d" % ttype)


def bf16_to_q8_0(raw, dims):
    """GGUF Q8_0 blocks in the layout of engine/src/model.c:quant_q8_0_bytes:
    d = amax / 127 as f16, q = roundf(x / d) as int8, 34 bytes per 32 weights."""
    u16 = np.frombuffer(raw, dtype=np.uint16).astype(np.uint32)
    f = (u16 << 16).view(np.float32).reshape(-1, 32)
    amax = np.abs(f).max(axis=1)
    d = (amax / np.float32(127.0)).astype(np.float32)
    id_ = np.where(d != 0.0, np.float32(1.0) / d, np.float32(0.0))
    y = f * id_[:, None]
    q = np.trunc(np.sign(y) * np.floor(np.abs(y) + np.float32(0.5))).astype(np.int8)
    nb = f.shape[0]
    out = np.empty((nb, 34), dtype=np.uint8)
    out[:, 0:2] = d.astype(np.float16).view(np.uint8).reshape(nb, 2)
    out[:, 2:] = q.view(np.uint8)
    return out.tobytes()


def main(src_path, out_path):
    with open(src_path, "rb") as f:
        if f.read(4) != b"GGUF":
            raise SystemExit("%s: not a GGUF file" % src_path)
        version = rd(f, "I")
        n_tensors = rd(f, "Q")
        n_kv = rd(f, "Q")
        if version != 3:
            raise SystemExit("%s: GGUF v%d, expected v3" % (src_path, version))

        alignment = 32
        for _ in range(n_kv):
            name = rd_str(f).decode()
            t = rd(f, "I")
            if name == "general.alignment" and t == T_U32:
                alignment = rd(f, "I")
            else:
                skip_value(f, t)

        tensors = []
        for _ in range(n_tensors):
            name = rd_str(f).decode()
            nd = rd(f, "I")
            dims = [rd(f, "Q") for _ in range(nd)]
            ttype = rd(f, "I")
            off = rd(f, "Q")
            tensors.append((name, dims, ttype, off))

        data_start = f.tell()
        data_start += (-data_start) % alignment

        names = {t[0] for t in tensors}
        missing = [n for n in RENAME if n not in names]
        if missing:
            raise SystemExit("source is not the Unsloth-format drafter, missing: %s" % ", ".join(missing))
        if n_tensors != 54:
            raise SystemExit("expected 54 tensors, got %d" % n_tensors)

        # Layout of the output data section; BF16 matrices become Q8_0.
        out_infos = []
        off = 0
        for name, dims, ttype, _ in tensors:
            if ttype == GGML_BF16 and len(dims) == 2 and dims[0] % 32 == 0:
                otype, nbytes = GGML_Q8_0, n_elems(dims) // 32 * 34
            else:
                otype, nbytes = ttype, src_bytes(ttype, dims)
            off += (-off) % alignment
            out_infos.append((RENAME.get(name, name), dims, otype, off, nbytes))
            off += nbytes
        data_len = off

        head = b"GGUF" + struct.pack("<IQQ", 3, n_tensors, len(META))
        for name, t, v in META:
            head += s_str(name) + struct.pack("<I", t) + w_value(t, v)
        for name, dims, otype, toff, _ in out_infos:
            head += s_str(name)
            head += struct.pack("<I", len(dims)) + b"".join(struct.pack("<Q", d) for d in dims)
            head += struct.pack("<IQ", otype, toff)
        head += b"\0" * ((-len(head)) % alignment)

        with open(out_path, "wb") as o:
            o.write(head)
            for (sname, dims, stype, soff), (_, _, otype, toff, nbytes) in zip(tensors, out_infos):
                o.write(b"\0" * (len(head) + toff - o.tell()))
                f.seek(data_start + soff)
                raw = f.read(src_bytes(stype, dims))
                if otype != stype:
                    raw = bf16_to_q8_0(raw, dims)
                assert len(raw) == nbytes
                o.write(raw)
            o.write(b"\0" * max(0, len(head) + data_len - o.tell()))

    print("wrote %s (%d tensors, %d bytes data)" % (out_path, n_tensors, data_len))


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("usage: convert_dspark_gguf.py SRC OUT")
    main(sys.argv[1], sys.argv[2])
