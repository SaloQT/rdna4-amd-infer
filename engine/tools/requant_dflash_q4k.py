#!/usr/bin/env python3
"""Requantize a DFlash2 GGUF drafter from Q8_0 (or F16/BF16/F32) to GGML Q4_K.

Converts the 5-layer attention/FFN linear weight matrices (attn_q/k/v/output,
ffn_gate/up/down, and fc.weight) to exact GGML Q4_K (superblock 256, 144 bytes,
matching engine/src/gguf.c, engine/src/model.c, and engine/src/cpu.c) while
preserving all GGUF metadata, norms, biases, conv tensors, and selector tables
byte-for-byte untouched.

Self-contained (Python 3 stdlib only; compiles a small C99 helper with gcc/cc
when available for fast CPU execution, with a pure-Python fallback and bit-level
Python round-trip dequant verification).

Usage:
  python3 engine/tools/requant_dflash_q4k.py \\
      ~/qwen4-halo/models/Qwen4-35B-A3B-Dflash2-Q8_0.gguf \\
      ~/qwen4-halo/models/Qwen4-35B-A3B-Dflash2-Q4_K.gguf
"""

import argparse
import ctypes
import hashlib
import math
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import time

GGML_F32 = 0
GGML_F16 = 1
GGML_Q4_0 = 2
GGML_Q5_0 = 6
GGML_Q5_1 = 7
GGML_Q8_0 = 8
GGML_Q2_K = 10
GGML_Q4_K = 12
GGML_Q5_K = 13
GGML_Q6_K = 14
GGML_IQ2_XXS = 16
GGML_IQ2_XS = 17
GGML_IQ3_XXS = 18
GGML_IQ1_S = 19
GGML_IQ4_NL = 20
GGML_IQ3_S = 21
GGML_IQ2_S = 22
GGML_IQ4_XS = 23
GGML_IQ1_M = 29
GGML_BF16 = 30
GGML_Q2_0 = 42

TYPE_INFO = {
    GGML_F32: ("F32", 1, 4),
    GGML_F16: ("F16", 1, 2),
    GGML_Q4_0: ("Q4_0", 32, 18),
    GGML_Q5_0: ("Q5_0", 32, 22),
    GGML_Q5_1: ("Q5_1", 32, 24),
    GGML_Q8_0: ("Q8_0", 32, 34),
    GGML_Q2_K: ("Q2_K", 256, 84),
    GGML_Q4_K: ("Q4_K", 256, 144),
    GGML_Q5_K: ("Q5_K", 256, 176),
    GGML_Q6_K: ("Q6_K", 256, 210),
    GGML_IQ2_XXS: ("IQ2_XXS", 256, 66),
    GGML_IQ2_XS: ("IQ2_XS", 256, 74),
    GGML_IQ3_XXS: ("IQ3_XXS", 256, 98),
    GGML_IQ1_S: ("IQ1_S", 256, 50),
    GGML_IQ4_NL: ("IQ4_NL", 32, 18),
    GGML_IQ3_S: ("IQ3_S", 256, 110),
    GGML_IQ2_S: ("IQ2_S", 256, 82),
    GGML_IQ4_XS: ("IQ4_XS", 256, 136),
    GGML_IQ1_M: ("IQ1_M", 256, 56),
    GGML_BF16: ("BF16", 1, 2),
    GGML_Q2_0: ("Q2_0", 64, 18),
}

GGUF_SCALAR = {
    0: "B",  # U8
    1: "b",  # I8
    2: "H",  # U16
    3: "h",  # I16
    4: "I",  # U32
    5: "i",  # I32
    6: "f",  # F32
    7: "?",  # BOOL
    10: "Q",  # U64
    11: "q",  # I64
    12: "d",  # F64
}

DEFAULT_QUANT_PATTERNS = (
    re.compile(r"^fc\.weight$"),
    re.compile(r"^blk\.\d+\.attn_(q|k|v|output)\.weight$"),
    re.compile(r"^blk\.\d+\.ffn_(gate|up|down)\.weight$"),
)

CONV_QUANT_PATTERNS = (
    re.compile(r"^blk\.\d+\.(attn|ffn)_conv_proj\.weight$"),
)

HOST_ONLY_TENSORS = frozenset({
    "selector_predecessor.weight",
    "selector_successor.weight",
})


def ggml_nbytes(ttype, n_elem):
    info = TYPE_INFO.get(ttype)
    if not info:
        raise ValueError(f"Unsupported GGML tensor type {ttype}")
    _, bs, bb = info
    if n_elem % bs != 0:
        raise ValueError(f"Element count {n_elem} not divisible by block size {bs} for {info[0]}")
    return (n_elem // bs) * bb


def ggml_type_name(ttype):
    info = TYPE_INFO.get(ttype)
    return info[0] if info else f"TYPE_{ttype}"


def align_up(offset, alignment):
    return (offset + alignment - 1) // alignment * alignment


def rd_fmt(f, fmt):
    n = struct.calcsize("<" + fmt)
    buf = f.read(n)
    if len(buf) != n:
        raise EOFError("Truncated GGUF file")
    return struct.unpack("<" + fmt, buf)[0]


def rd_str(f):
    n = rd_fmt(f, "Q")
    b = f.read(n)
    if len(b) != n:
        raise EOFError("Truncated GGUF string")
    return b.decode("utf-8", "strict")


def skip_kv_val(f, vtype, depth=0):
    if vtype in GGUF_SCALAR:
        return rd_fmt(f, GGUF_SCALAR[vtype])
    if vtype == 8:
        return rd_str(f)
    if vtype == 9:
        if depth > 4:
            raise ValueError("GGUF array nested too deeply")
        atype = rd_fmt(f, "I")
        alen = rd_fmt(f, "Q")
        if atype in GGUF_SCALAR:
            sz = struct.calcsize("<" + GGUF_SCALAR[atype])
            f.seek(alen * sz, os.SEEK_CUR)
            return None
        for _ in range(alen):
            skip_kv_val(f, atype, depth + 1)
        return None
    raise ValueError(f"Unknown GGUF KV value type {vtype}")


def parse_gguf(path):
    """Parse GGUF v3 header, raw KV byte range, and tensor directory."""
    file_size = os.path.getsize(path)
    with open(path, "rb") as f:
        magic = f.read(4)
        if magic != b"GGUF":
            raise ValueError(f"{path}: not a GGUF file")
        version = rd_fmt(f, "I")
        if version != 3:
            raise ValueError(f"{path}: GGUF version {version} (expected 3)")
        n_tensors = rd_fmt(f, "Q")
        n_kv = rd_fmt(f, "Q")

        kv_start = f.tell()
        alignment = 32
        arch = None
        for _ in range(n_kv):
            key = rd_str(f)
            vtype = rd_fmt(f, "I")
            val = skip_kv_val(f, vtype)
            if key == "general.alignment" and vtype == 4:
                alignment = int(val)
            elif key == "general.architecture" and vtype == 8:
                arch = val
        kv_end = f.tell()

        if alignment == 0 or (alignment & (alignment - 1)) != 0:
            raise ValueError(f"{path}: invalid alignment {alignment}")

        f.seek(kv_start)
        raw_kv = f.read(kv_end - kv_start)
        f.seek(kv_end)

        tensors = []
        for _ in range(n_tensors):
            name = rd_str(f)
            n_dims = rd_fmt(f, "I")
            if n_dims < 1 or n_dims > 4:
                raise ValueError(f"{path}: tensor {name} has invalid n_dims={n_dims}")
            dims = [rd_fmt(f, "Q") for _ in range(n_dims)]
            ttype = rd_fmt(f, "I")
            offset = rd_fmt(f, "Q")
            n_elem = 1
            for d in dims:
                n_elem *= d
            nbytes = ggml_nbytes(ttype, n_elem)
            tensors.append({
                "name": name,
                "n_dims": n_dims,
                "dims": dims,
                "n_elem": n_elem,
                "type": ttype,
                "offset": offset,
                "nbytes": nbytes,
            })

        data_off = align_up(f.tell(), alignment)
        for t in tensors:
            if t["offset"] % alignment != 0:
                raise ValueError(f"{path}: tensor {t['name']} offset {t['offset']} not aligned to {alignment}")
            end = data_off + t["offset"] + t["nbytes"]
            if end > file_size:
                raise ValueError(f"{path}: tensor {t['name']} exceeds file size ({end} > {file_size})")

    return {
        "path": path,
        "file_size": file_size,
        "version": version,
        "n_tensors": n_tensors,
        "n_kv": n_kv,
        "alignment": alignment,
        "arch": arch,
        "raw_kv": raw_kv,
        "data_off": data_off,
        "tensors": tensors,
    }


def should_quantize(t, include_conv=False):
    if t["n_dims"] != 2:
        return False
    if t["dims"][0] % 256 != 0:
        return False
    if t["type"] not in (GGML_Q8_0, GGML_F32, GGML_F16, GGML_BF16):
        return False
    name = t["name"]
    pats = DEFAULT_QUANT_PATTERNS + (CONV_QUANT_PATTERNS if include_conv else ())
    return any(p.match(name) for p in pats)


# ---- Pure-Python exact IEEE f16 and GGML Q4_K reference dequantizer ----
# Mirrors engine/src/model.c (q4k_scale_min, dequant_raw GGML_Q4_K) bit-for-bit.

def py_f16_to_f32(h):
    return struct.unpack("<e", struct.pack("<H", h))[0]


def py_f32_to_f16_bits(val):
    # Clamp overflow to f16 inf matching IEEE round-to-nearest-even.
    if math.isnan(val):
        return 0x7E00
    if val >= 65520.0:
        return 0x7C00
    if val <= -65520.0:
        return 0xFC00
    return struct.unpack("<H", struct.pack("<e", val))[0]


def py_q4k_scale_min(j, sc_bytes):
    if j < 4:
        return sc_bytes[j] & 63, sc_bytes[j + 4] & 63
    return (
        (sc_bytes[j + 4] & 0xF) | ((sc_bytes[j - 4] >> 6) << 4),
        (sc_bytes[j + 4] >> 4) | ((sc_bytes[j] >> 6) << 4),
    )


def py_dequant_q4k_block(blk):
    """Dequantize one 144-byte GGML Q4_K superblock to 256 float32 values."""
    d = py_f16_to_f32(blk[0] | (blk[1] << 8))
    dmin = py_f16_to_f32(blk[2] | (blk[3] << 8))
    sc = blk[4:16]
    qs = blk[16:144]
    out = [0.0] * 256
    for g in range(4):
        s0, m0 = py_q4k_scale_min(2 * g, sc)
        s1, m1 = py_q4k_scale_min(2 * g + 1, sc)
        d1 = math.fsum([0.0]) + (d * s0)
        mm1 = dmin * m0
        d2 = d * s1
        mm2 = dmin * m1
        base_q = 32 * g
        base_y = 64 * g
        for l in range(32):
            qb = qs[base_q + l]
            out[base_y + l] = d1 * float(qb & 0xF) - mm1
            out[base_y + 32 + l] = d2 * float(qb >> 4) - mm2
    return out


def py_dequant_q8_0_block(blk):
    d = py_f16_to_f32(blk[0] | (blk[1] << 8))
    return [d * float(b - 256 if b >= 128 else b) for b in blk[2:34]]


def py_quant_q4k_block(xb):
    """Pure-Python fallback Q4_K quantizer for one 256-float superblock."""
    scales = [0.0] * 8
    mins = [0.0] * 8
    max_s = 0.0
    max_m = 0.0
    for is_ in range(8):
        xs = xb[32 * is_: 32 * is_ + 32]
        xmin = min(0.0, min(xs))
        xmax = max(0.0, max(xs))
        m = -xmin
        s = (xmax + m) / 15.0
        if s > 0.0:
            avx = math.sqrt(sum(v * v for v in xs) / 32.0)
            w = [avx + v * v for v in xs]
            sw = sum(w)
            swx = sum(w[l] * xs[l] for l in range(32))
            for _ in range(3):
                isc = 1.0 / s if s > 0.0 else 0.0
                swq = swq2 = swqx = 0.0
                for l in range(32):
                    q = int(round((xs[l] + m) * isc))
                    q = 0 if q < 0 else (15 if q > 15 else q)
                    wq = w[l] * q
                    swq += wq
                    swq2 += wq * q
                    swqx += wq * xs[l]
                det = sw * swq2 - swq * swq
                if det > 0.0:
                    ns = (sw * swqx - swq * swx) / det
                    nm = (swq * swqx - swq2 * swx) / det
                    if nm < 0.0:
                        nm = 0.0
                        ns = swqx / swq2 if swq2 > 0.0 else 0.0
                    if ns < 0.0:
                        ns = 0.0
                    s, m = ns, nm
        else:
            s = m = 0.0
        scales[is_] = s
        mins[is_] = m
        if s > max_s:
            max_s = s
        if m > max_m:
            max_m = m

    hd = py_f32_to_f16_bits(max_s / 63.0)
    hm = py_f32_to_f16_bits(max_m / 63.0)
    d = py_f16_to_f32(hd)
    dmin = py_f16_to_f32(hm)
    id_ = 1.0 / d if d > 0.0 else 0.0
    idm = 1.0 / dmin if dmin > 0.0 else 0.0
    ls = [max(0, min(63, int(round(scales[i] * id_)))) for i in range(8)]
    lm = [max(0, min(63, int(round(mins[i] * idm)))) for i in range(8)]

    out = bytearray(144)
    out[0] = hd & 0xFF
    out[1] = (hd >> 8) & 0xFF
    out[2] = hm & 0xFF
    out[3] = (hm >> 8) & 0xFF
    for j in range(4):
        out[4 + j] = (ls[j] & 63) | ((ls[j + 4] >> 4) << 6)
        out[8 + j] = (lm[j] & 63) | ((lm[j + 4] >> 4) << 6)
        out[12 + j] = (ls[j + 4] & 0xF) | ((lm[j + 4] & 0xF) << 4)
    for g in range(4):
        i0, i1 = 2 * g, 2 * g + 1
        dl0, ml0 = d * ls[i0], dmin * lm[i0]
        dl1, ml1 = d * ls[i1], dmin * lm[i1]
        idl0 = 1.0 / dl0 if dl0 > 0.0 else 0.0
        idl1 = 1.0 / dl1 if dl1 > 0.0 else 0.0
        x0 = xb[32 * i0: 32 * i0 + 32]
        x1 = xb[32 * i1: 32 * i1 + 32]
        base = 16 + 32 * g
        for l in range(32):
            q0 = int(round((x0[l] + ml0) * idl0)) if dl0 > 0.0 else 0
            q1 = int(round((x1[l] + ml1) * idl1)) if dl1 > 0.0 else 0
            q0 = 0 if q0 < 0 else (15 if q0 > 15 else q0)
            q1 = 0 if q1 < 0 else (15 if q1 > 15 else q1)
            out[base + l] = q0 | (q1 << 4)
    return bytes(out)


# ---- Embedded C99 native accelerator (compiled on demand, <= 4 pthreads) ----

C_ACCEL_SRC = r"""
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static float f16_to_f32(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t man = h & 0x3FFu;
    uint32_t bits;
    if (exp == 0u) {
        if (man == 0u) {
            bits = sign;
        } else {
            exp = 127u - 15u + 1u;
            while ((man & 0x400u) == 0u) {
                man <<= 1;
                exp--;
            }
            bits = sign | (exp << 23) | ((man & 0x3FFu) << 13);
        }
    } else if (exp == 31u) {
        bits = sign | 0x7F800000u | (man << 13);
    } else {
        bits = sign | ((exp + 127u - 15u) << 23) | (man << 13);
    }
    float f;
    memcpy(&f, &bits, 4);
    return f;
}

static uint16_t f32_to_f16(float f) {
    uint32_t x;
    memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000u;
    const uint32_t ax = x & 0x7FFFFFFFu;
    if (ax >= 0x7F800000u) return (uint16_t)(sign | 0x7C00u | (ax > 0x7F800000u ? 0x200u : 0u));
    if (ax >= 0x477FF000u) return (uint16_t)(sign | 0x7C00u);
    if (ax < 0x38800000u) {
        if (ax < 0x33000000u) return (uint16_t)sign;
        const uint32_t m = (ax & 0x7FFFFFu) | 0x800000u;
        const int shift = 126 - (int)(ax >> 23);
        uint32_t h = m >> shift;
        const uint32_t rem = m & ((1u << shift) - 1u);
        const uint32_t half = 1u << (shift - 1);
        if (rem > half || (rem == half && (h & 1u))) h++;
        return (uint16_t)(sign | h);
    }
    uint32_t h = (ax >> 13) - (112u << 10);
    const uint32_t rem = ax & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (h & 1u))) h++;
    return (uint16_t)(sign | h);
}

static void q4k_scale_min(int j, const uint8_t *q, uint8_t *sc, uint8_t *m) {
    if (j < 4) {
        *sc = q[j] & 63u;
        *m = q[j + 4] & 63u;
    } else {
        *sc = (uint8_t)((q[j + 4] & 0xFu) | ((q[j - 4] >> 6) << 4));
        *m = (uint8_t)((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
    }
}

static void dequant_src_range(uint32_t ttype, const uint8_t *src, uint64_t sb0, uint64_t sb1, float *out) {
    const uint64_t e0 = sb0 * 256u;
    const uint64_t n = (sb1 - sb0) * 256u;
    if (ttype == 8u) { /* GGML_Q8_0 */
        for (uint64_t b = sb0 * 8u; b < sb1 * 8u; b++) {
            const uint8_t *blk = src + b * 34u;
            uint16_t h;
            memcpy(&h, blk, 2);
            const float d = f16_to_f32(h);
            float *y = out + (b * 32u - e0);
            for (int j = 0; j < 32; j++) y[j] = d * (float)(int8_t)blk[2 + j];
        }
    } else if (ttype == 0u) { /* GGML_F32 */
        memcpy(out, src + e0 * 4u, (size_t)(n * 4u));
    } else if (ttype == 1u) { /* GGML_F16 */
        for (uint64_t i = 0; i < n; i++) {
            uint16_t h;
            memcpy(&h, src + (e0 + i) * 2u, 2);
            out[i] = f16_to_f32(h);
        }
    } else if (ttype == 30u) { /* GGML_BF16 */
        for (uint64_t i = 0; i < n; i++) {
            uint16_t h;
            memcpy(&h, src + (e0 + i) * 2u, 2);
            uint32_t u = (uint32_t)h << 16;
            memcpy(&out[i], &u, 4);
        }
    }
}

static void dequant_q4k_one(const uint8_t *blk, float *y) {
    const uint8_t *sc = blk + 4;
    const uint8_t *q = blk + 16;
    uint16_t h0, h1;
    memcpy(&h0, blk, 2);
    memcpy(&h1, blk + 2, 2);
    const float d = f16_to_f32(h0), dmin = f16_to_f32(h1);
    for (int j = 0, is = 0; j < 256; j += 64, is += 2, q += 32) {
        uint8_t s0, m0, s1, m1;
        q4k_scale_min(is, sc, &s0, &m0);
        q4k_scale_min(is + 1, sc, &s1, &m1);
        const float d1 = d * (float)s0, mm1 = dmin * (float)m0;
        const float d2 = d * (float)s1, mm2 = dmin * (float)m1;
        for (int l = 0; l < 32; l++) {
            y[j + l] = d1 * (float)(q[l] & 0xFu) - mm1;
            y[j + 32 + l] = d2 * (float)(q[l] >> 4) - mm2;
        }
    }
}

static void quant_q4k_one(const float *xb, uint8_t *p) {
    float scales[8], mins[8], max_s = 0.0f, max_m = 0.0f;
    for (int is = 0; is < 8; is++) {
        const float *xs = xb + 32 * is;
        float xmin = 0.0f, xmax = 0.0f, sumx2 = 0.0f;
        for (int l = 0; l < 32; l++) {
            const float v = xs[l];
            if (v < xmin) xmin = v;
            if (v > xmax) xmax = v;
            sumx2 += v * v;
        }
        float m = -xmin, s = (xmax + m) * (1.0f / 15.0f);
        if (s > 0.0f) {
            const float avx = sqrtf(sumx2 * (1.0f / 32.0f));
            float w[32], sw = 0.0f, swx = 0.0f;
            for (int l = 0; l < 32; l++) {
                const float wl = avx + xs[l] * xs[l];
                w[l] = wl;
                sw += wl;
                swx += wl * xs[l];
            }
            /* Grid search (llama.cpp make_qkx2_quants style) + 2 WLS polish steps. */
            float best_err = 1e30f, best_s = s, best_m = m;
            const float rng = xmax - xmin;
            for (int st = 0; st <= 20; st++) {
                const float isc = (14.0f + 0.1f * (float)st) / rng;
                float swq = 0.0f, swq2 = 0.0f, swqx = 0.0f;
                int qq[32];
                for (int l = 0; l < 32; l++) {
                    int q = (int)lrintf((xs[l] - xmin) * isc);
                    q = q < 0 ? 0 : q > 15 ? 15 : q;
                    qq[l] = q;
                    const float fq = (float)q, wq = w[l] * fq;
                    swq += wq; swq2 += wq * fq; swqx += wq * xs[l];
                }
                const float det = sw * swq2 - swq * swq;
                float ns = s, nm = m;
                if (det > 0.0f) {
                    ns = (sw * swqx - swq * swx) / det;
                    nm = (swq * swqx - swq2 * swx) / det;
                    if (nm < 0.0f) { nm = 0.0f; ns = swq2 > 0.0f ? swqx / swq2 : 0.0f; }
                    if (ns < 0.0f) ns = 0.0f;
                }
                float err = 0.0f;
                for (int l = 0; l < 32; l++) {
                    const float df = ns * (float)qq[l] - nm - xs[l];
                    err += w[l] * df * df;
                }
                if (err < best_err) { best_err = err; best_s = ns; best_m = nm; }
            }
            s = best_s;
            m = best_m;
            for (int it = 0; it < 2; it++) {
                const float isc = s > 0.0f ? 1.0f / s : 0.0f;
                float swq = 0.0f, swq2 = 0.0f, swqx = 0.0f;
                for (int l = 0; l < 32; l++) {
                    int q = (int)lrintf((xs[l] + m) * isc);
                    q = q < 0 ? 0 : q > 15 ? 15 : q;
                    const float fq = (float)q, wq = w[l] * fq;
                    swq += wq; swq2 += wq * fq; swqx += wq * xs[l];
                }
                const float det = sw * swq2 - swq * swq;
                if (det > 0.0f) {
                    float ns = (sw * swqx - swq * swx) / det;
                    float nm = (swq * swqx - swq2 * swx) / det;
                    if (nm < 0.0f) { nm = 0.0f; ns = swq2 > 0.0f ? swqx / swq2 : 0.0f; }
                    if (ns < 0.0f) ns = 0.0f;
                    s = ns; m = nm;
                }
            }
        } else {
            s = 0.0f; m = 0.0f;
        }
        scales[is] = s;
        mins[is] = m;
        if (s > max_s) max_s = s;
        if (m > max_m) max_m = m;
    }
    const uint16_t hd = f32_to_f16(max_s * (1.0f / 63.0f));
    const uint16_t hm = f32_to_f16(max_m * (1.0f / 63.0f));
    const float d = f16_to_f32(hd), dmin = f16_to_f32(hm);
    const float id = d > 0.0f ? 1.0f / d : 0.0f;
    const float idm = dmin > 0.0f ? 1.0f / dmin : 0.0f;
    memcpy(p, &hd, 2);
    memcpy(p + 2, &hm, 2);
    uint8_t ls[8], lm[8];
    for (int is = 0; is < 8; is++) {
        int s6 = (int)lrintf(scales[is] * id);
        int m6 = (int)lrintf(mins[is] * idm);
        ls[is] = (uint8_t)(s6 < 0 ? 0 : s6 > 63 ? 63 : s6);
        lm[is] = (uint8_t)(m6 < 0 ? 0 : m6 > 63 ? 63 : m6);
    }
    uint8_t *sc = p + 4;
    for (int j = 0; j < 4; j++) {
        sc[j] = (uint8_t)((ls[j] & 63u) | ((ls[j + 4] >> 4) << 6));
        sc[j + 4] = (uint8_t)((lm[j] & 63u) | ((lm[j + 4] >> 4) << 6));
        sc[j + 8] = (uint8_t)((ls[j + 4] & 0xFu) | ((lm[j + 4] & 0xFu) << 4));
    }
    uint8_t *qs = p + 16;
    for (int g = 0; g < 4; g++) {
        const int i0 = 2 * g, i1 = 2 * g + 1;
        const float dl0 = d * (float)ls[i0], ml0 = dmin * (float)lm[i0], idl0 = dl0 > 0.0f ? 1.0f / dl0 : 0.0f;
        const float dl1 = d * (float)ls[i1], ml1 = dmin * (float)lm[i1], idl1 = dl1 > 0.0f ? 1.0f / dl1 : 0.0f;
        const float *x0 = xb + 32 * i0, *x1 = xb + 32 * i1;
        uint8_t *qg = qs + 32 * g;
        for (int l = 0; l < 32; l++) {
            int q0 = dl0 > 0.0f ? (int)lrintf((x0[l] + ml0) * idl0) : 0;
            int q1 = dl1 > 0.0f ? (int)lrintf((x1[l] + ml1) * idl1) : 0;
            q0 = q0 < 0 ? 0 : q0 > 15 ? 15 : q0;
            q1 = q1 < 0 ? 0 : q1 > 15 ? 15 : q1;
            qg[l] = (uint8_t)(q0 | (q1 << 4));
        }
    }
}

typedef struct {
    uint32_t ttype;
    const uint8_t *src;
    uint8_t *dst;
    uint64_t sb0, sb1;
    int verify_only;
    double s_a2, s_b2, s_ab, s_e2, max_abs;
    uint64_t nonfinite;
} worker_arg;

static void *worker_fn(void *vp) {
    worker_arg *a = (worker_arg *)vp;
    float orig[256], deq[256];
    double s_a2 = 0.0, s_b2 = 0.0, s_ab = 0.0, s_e2 = 0.0, mx = 0.0;
    uint64_t nf = 0;
    for (uint64_t sb = a->sb0; sb < a->sb1; sb++) {
        dequant_src_range(a->ttype, a->src, sb, sb + 1u, orig);
        uint8_t *blk = a->dst + sb * 144u;
        if (!a->verify_only) quant_q4k_one(orig, blk);
        dequant_q4k_one(blk, deq);
        for (int i = 0; i < 256; i++) {
            const double va = orig[i], vb = deq[i];
            if (!isfinite(vb)) nf++;
            const double df = vb - va;
            s_a2 += va * va;
            s_b2 += vb * vb;
            s_ab += va * vb;
            s_e2 += df * df;
            const double ad = fabs(df);
            if (ad > mx) mx = ad;
        }
    }
    a->s_a2 = s_a2;
    a->s_b2 = s_b2;
    a->s_ab = s_ab;
    a->s_e2 = s_e2;
    a->max_abs = mx;
    a->nonfinite = nf;
    return NULL;
}

void requant_tensor_q4k(uint32_t ttype, const uint8_t *src, uint64_t n_sb, uint8_t *dst,
                        int n_threads, int verify_only, double *stats_out) {
    if (n_threads < 1) n_threads = 1;
    if (n_threads > 4) n_threads = 4;
    if ((uint64_t)n_threads > n_sb) n_threads = (int)(n_sb ? n_sb : 1);
    worker_arg args[4];
    pthread_t th[4];
    for (int t = 0; t < n_threads; t++) {
        args[t].ttype = ttype;
        args[t].src = src;
        args[t].dst = dst;
        args[t].sb0 = (n_sb * (uint64_t)t) / (uint64_t)n_threads;
        args[t].sb1 = (n_sb * (uint64_t)(t + 1)) / (uint64_t)n_threads;
        args[t].verify_only = verify_only;
    }
    for (int t = 1; t < n_threads; t++) pthread_create(&th[t], NULL, worker_fn, &args[t]);
    worker_fn(&args[0]);
    for (int t = 1; t < n_threads; t++) pthread_join(th[t], NULL);
    double s_a2 = 0.0, s_b2 = 0.0, s_ab = 0.0, s_e2 = 0.0, mx = 0.0;
    uint64_t nf = 0;
    for (int t = 0; t < n_threads; t++) {
        s_a2 += args[t].s_a2;
        s_b2 += args[t].s_b2;
        s_ab += args[t].s_ab;
        s_e2 += args[t].s_e2;
        if (args[t].max_abs > mx) mx = args[t].max_abs;
        nf += args[t].nonfinite;
    }
    stats_out[0] = s_a2;
    stats_out[1] = s_b2;
    stats_out[2] = s_ab;
    stats_out[3] = s_e2;
    stats_out[4] = mx;
    stats_out[5] = (double)nf;
}

void dequant_q4k_blocks(const uint8_t *src, uint64_t n_sb, float *out) {
    for (uint64_t sb = 0; sb < n_sb; sb++) dequant_q4k_one(src + sb * 144u, out + sb * 256u);
}
"""


class CAccelerator:
    def __init__(self):
        self.tmpdir = None
        self.lib = None

    def __enter__(self):
        cc = shutil.which("gcc") or shutil.which("cc")
        if not cc or os.name == "nt":
            return None
        self.tmpdir = tempfile.mkdtemp(prefix="requant_q4k_")
        c_path = os.path.join(self.tmpdir, "q4k.c")
        so_path = os.path.join(self.tmpdir, "q4k.so")
        with open(c_path, "w", encoding="utf-8") as f:
            f.write(C_ACCEL_SRC)
        cmd = [cc, "-O3", "-march=native", "-shared", "-fPIC", c_path, "-o", so_path, "-lm", "-lpthread"]
        res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        if res.returncode != 0:
            shutil.rmtree(self.tmpdir, ignore_errors=True)
            self.tmpdir = None
            return None
        lib = ctypes.CDLL(so_path)
        lib.requant_tensor_q4k.argtypes = [
            ctypes.c_uint32,
            ctypes.c_void_p,
            ctypes.c_uint64,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_double),
        ]
        lib.dequant_q4k_blocks.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_void_p]
        self.lib = lib
        return self

    def __exit__(self, exc_type, exc, tb):
        if self.tmpdir:
            shutil.rmtree(self.tmpdir, ignore_errors=True)

    def requant_and_verify(self, ttype, src_bytes, n_elem, threads):
        n_sb = n_elem // 256
        src_buf = (ctypes.c_uint8 * len(src_bytes)).from_buffer_copy(src_bytes)
        dst_buf = (ctypes.c_uint8 * (n_sb * 144))()
        stats = (ctypes.c_double * 6)()
        self.lib.requant_tensor_q4k(ttype, src_buf, n_sb, dst_buf, threads, 0, stats)
        raw_out = bytes(dst_buf)
        # Cross-check C dequant against independent pure-Python reference on 4 blocks.
        check_indices = sorted({0, n_sb // 3, (2 * n_sb) // 3, n_sb - 1})
        c_tmp = (ctypes.c_float * 256)()
        for idx in check_indices:
            blk = raw_out[idx * 144: (idx + 1) * 144]
            self.lib.dequant_q4k_blocks(blk, 1, c_tmp)
            py_vals = py_dequant_q4k_block(blk)
            for j in range(256):
                if abs(c_tmp[j] - py_vals[j]) > 1e-7:
                    raise RuntimeError(f"C vs Python Q4_K dequant mismatch at block {idx} elem {j}: {c_tmp[j]} vs {py_vals[j]}")
        return raw_out, tuple(stats[i] for i in range(6))

    def verify_existing(self, ttype, src_bytes, q4k_bytes, n_elem, threads):
        n_sb = n_elem // 256
        src_buf = (ctypes.c_uint8 * len(src_bytes)).from_buffer_copy(src_bytes)
        dst_buf = (ctypes.c_uint8 * len(q4k_bytes)).from_buffer_copy(q4k_bytes)
        stats = (ctypes.c_double * 6)()
        self.lib.requant_tensor_q4k(ttype, src_buf, n_sb, dst_buf, threads, 1, stats)
        return tuple(stats[i] for i in range(6))


def py_requant_and_verify(ttype, src_bytes, n_elem):
    """Pure-Python fallback quantizer + exact round-trip verifier."""
    if ttype != GGML_Q8_0:
        raise ValueError("Pure-Python fallback only supports Q8_0 input tensors (install gcc for F16/BF16/F32)")
    n_sb = n_elem // 256
    out = bytearray(n_sb * 144)
    s_a2 = s_b2 = s_ab = s_e2 = mx = 0.0
    nf = 0
    for sb in range(n_sb):
        orig = []
        for k in range(8):
            off = (sb * 8 + k) * 34
            orig.extend(py_dequant_q8_0_block(src_bytes[off: off + 34]))
        qblk = py_quant_q4k_block(orig)
        out[sb * 144: (sb + 1) * 144] = qblk
        deq = py_dequant_q4k_block(qblk)
        for va, vb in zip(orig, deq):
            if not math.isfinite(vb):
                nf += 1
            df = vb - va
            s_a2 += va * va
            s_b2 += vb * vb
            s_ab += va * vb
            s_e2 += df * df
            ad = abs(df)
            if ad > mx:
                mx = ad
    return bytes(out), (s_a2, s_b2, s_ab, s_e2, mx, float(nf))


def sha256_file_slice(f, offset, length):
    h = hashlib.sha256()
    f.seek(offset)
    left = length
    while left > 0:
        chunk = f.read(min(left, 1 << 20))
        if not chunk:
            raise EOFError("Unexpected EOF during sha256")
        h.update(chunk)
        left -= len(chunk)
    return h.hexdigest()


def summarize_stats(stats, n_elem):
    s_a2, s_b2, s_ab, s_e2, max_abs, nonfinite = stats
    rms_err = math.sqrt(s_e2 / n_elem) if n_elem else 0.0
    rel_rms = math.sqrt(s_e2 / s_a2) if s_a2 > 0.0 else 0.0
    cos = s_ab / math.sqrt(s_a2 * s_b2) if (s_a2 > 0.0 and s_b2 > 0.0) else 1.0
    return rms_err, rel_rms, max_abs, cos, int(nonfinite)


def write_gguf(out_path, src_info, out_tensors, data_provider):
    """Write GGUF v3 file atomically with exact alignment and preserved KV bytes."""
    alignment = src_info["alignment"]
    tmp_path = out_path + ".tmp"
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)

    # Compute aligned tensor offsets in the data section.
    cur_off = 0
    for t in out_tensors:
        cur_off = align_up(cur_off, alignment)
        t["new_offset"] = cur_off
        cur_off += t["new_nbytes"]

    with open(tmp_path, "wb") as wf:
        wf.write(b"GGUF")
        wf.write(struct.pack("<IQQ", src_info["version"], len(out_tensors), src_info["n_kv"]))
        wf.write(src_info["raw_kv"])
        for t in out_tensors:
            nb = t["name"].encode("utf-8")
            wf.write(struct.pack("<Q", len(nb)))
            wf.write(nb)
            wf.write(struct.pack("<I", t["n_dims"]))
            for d in t["dims"]:
                wf.write(struct.pack("<Q", d))
            wf.write(struct.pack("<IQ", t["new_type"], t["new_offset"]))
        header_end = wf.tell()
        data_off = align_up(header_end, alignment)
        if data_off > header_end:
            wf.write(b"\x00" * (data_off - header_end))

        written_off = 0
        for t in out_tensors:
            pad = t["new_offset"] - written_off
            if pad > 0:
                wf.write(b"\x00" * pad)
                written_off += pad
            data_provider(t, wf)
            written_off += t["new_nbytes"]
        wf.flush()
        os.fsync(wf.fileno())

    os.replace(tmp_path, out_path)


def main():
    ap = argparse.ArgumentParser(description="Requantize DFlash2 GGUF linear weights from Q8_0 to GGML Q4_K.")
    ap.add_argument(
        "input",
        nargs="?",
        default=os.path.expanduser("~/qwen4-halo/models/Qwen4-35B-A3B-Dflash2-Q8_0.gguf"),
        help="Input DFlash2 GGUF path",
    )
    ap.add_argument(
        "output",
        nargs="?",
        default=os.path.expanduser("~/qwen4-halo/models/Qwen4-35B-A3B-Dflash2-Q4_K.gguf"),
        help="Output Q4_K DFlash2 GGUF path",
    )
    ap.add_argument("--threads", type=int, default=4, help="CPU worker threads (1..4, default 4)")
    ap.add_argument("--include-conv", action="store_true", help="Also quantize attn_conv_proj and ffn_conv_proj to Q4_K")
    ap.add_argument("--min-cos", type=float, default=0.995, help="Minimum required round-trip cosine similarity (default 0.995)")
    ap.add_argument("--verify-only", action="store_true", help="Verify an existing output GGUF against input without rewriting")
    args = ap.parse_args()

    threads = max(1, min(4, args.threads))
    inp = os.path.expanduser(args.input)
    outp = os.path.expanduser(args.output)
    if os.path.abspath(inp) == os.path.abspath(outp):
        sys.exit("Refusing to overwrite input file in place")

    t_start = time.time()
    src = parse_gguf(inp)
    if src["arch"] != "dflash":
        print(f"WARNING: general.architecture is {src['arch']!r}, expected 'dflash'", file=sys.stderr)

    print(
        f"Input: {inp} ({src['file_size'] / 1e6:.2f} MB, {src['n_tensors']} tensors, "
        f"{src['n_kv']} KV keys, align={src['alignment']}, arch={src['arch']})"
    )

    out_tensors = []
    quant_blobs = {}
    tot_a2 = tot_b2 = tot_ab = tot_e2 = tot_max = 0.0
    tot_q_elems = 0
    old_gpu_bytes = 0
    new_gpu_bytes = 0
    old_q_bytes = 0
    new_q_bytes = 0
    min_cos_seen = 1.0
    min_cos_name = ""

    with CAccelerator() as accel:
        engine_tag = f"C99 native ({threads} threads)" if accel else "pure-Python fallback"
        print(f"Quantizer backend: {engine_tag}")
        if args.verify_only:
            dst = parse_gguf(outp)
            dst_map = {t["name"]: t for t in dst["tensors"]}
            if dst["raw_kv"] != src["raw_kv"]:
                sys.exit("FAIL: KV metadata differs between input and output GGUF")
            with open(inp, "rb") as rf, open(outp, "rb") as df:
                for t in src["tensors"]:
                    dt = dst_map.get(t["name"])
                    if not dt:
                        sys.exit(f"FAIL: missing tensor {t['name']} in output")
                    if dt["dims"] != t["dims"]:
                        sys.exit(f"FAIL: shape mismatch on {t['name']}")
                    if dt["type"] == GGML_Q4_K and t["type"] != GGML_Q4_K:
                        rf.seek(src["data_off"] + t["offset"])
                        sraw = rf.read(t["nbytes"])
                        df.seek(dst["data_off"] + dt["offset"])
                        qraw = df.read(dt["nbytes"])
                        if accel:
                            st = accel.verify_existing(t["type"], sraw, qraw, t["n_elem"], threads)
                        else:
                            sys.exit("verify-only requires gcc C accelerator")
                        rms_e, rel_r, mx, cos, nf = summarize_stats(st, t["n_elem"])
                        if nf or cos < args.min_cos:
                            sys.exit(f"FAIL: {t['name']} cos={cos:.6f} nonfinite={nf}")
                        print(f"  OK {t['name']:32s} Q4_K rel_rms={rel_r:.5f} cos={cos:.6f} max_abs={mx:.5f}")
                    else:
                        h1 = sha256_file_slice(rf, src["data_off"] + t["offset"], t["nbytes"])
                        h2 = sha256_file_slice(df, dst["data_off"] + dt["offset"], dt["nbytes"])
                        if h1 != h2 or dt["type"] != t["type"]:
                            sys.exit(f"FAIL: untouched tensor {t['name']} sha256/type mismatch")
            print("Verify-only PASSED (all metadata, untouched tensors, and Q4_K round-trip metrics verified).")
            return

        print(f"\n{'Tensor':34s} {'Shape':14s} {'Type':12s} {'Size (MB)':17s} {'RMS err':9s} {'RelRMS':8s} {'CosSim':9s} {'MaxAbs':8s}")
        print("-" * 118)
        with open(inp, "rb") as rf:
            for t in src["tensors"]:
                is_gpu_mat = t["n_dims"] == 2 and t["name"] not in HOST_ONLY_TENSORS
                if is_gpu_mat:
                    old_gpu_bytes += t["nbytes"]
                q_it = should_quantize(t, include_conv=args.include_conv)
                nt = dict(t)
                if q_it:
                    rf.seek(src["data_off"] + t["offset"])
                    raw_src = rf.read(t["nbytes"])
                    if accel:
                        raw_q4k, st = accel.requant_and_verify(t["type"], raw_src, t["n_elem"], threads)
                    else:
                        raw_q4k, st = py_requant_and_verify(t["type"], raw_src, t["n_elem"])
                    rms_e, rel_r, mx, cos, nf = summarize_stats(st, t["n_elem"])
                    if nf != 0:
                        sys.exit(f"FAIL: {t['name']} produced {nf} non-finite dequant values")
                    if cos < args.min_cos:
                        sys.exit(f"FAIL: {t['name']} cosine similarity {cos:.6f} < {args.min_cos:.6f}")
                    if cos < min_cos_seen:
                        min_cos_seen = cos
                        min_cos_name = t["name"]
                    tot_a2 += st[0]
                    tot_b2 += st[1]
                    tot_ab += st[2]
                    tot_e2 += st[3]
                    tot_max = max(tot_max, st[4])
                    tot_q_elems += t["n_elem"]
                    nt["new_type"] = GGML_Q4_K
                    nt["new_nbytes"] = len(raw_q4k)
                    quant_blobs[t["name"]] = raw_q4k
                    old_q_bytes += t["nbytes"]
                    new_q_bytes += nt["new_nbytes"]
                    if is_gpu_mat:
                        new_gpu_bytes += nt["new_nbytes"]
                    shape_s = "x".join(str(d) for d in t["dims"])
                    type_s = f"{ggml_type_name(t['type'])}->Q4_K"
                    sz_s = f"{t['nbytes']/1e6:6.2f} -> {nt['new_nbytes']/1e6:6.2f}"
                    print(f"{t['name']:34s} {shape_s:14s} {type_s:12s} {sz_s:17s} {rms_e:9.6f} {rel_r:8.5f} {cos:9.6f} {mx:8.5f}")
                else:
                    nt["new_type"] = t["type"]
                    nt["new_nbytes"] = t["nbytes"]
                    if is_gpu_mat:
                        new_gpu_bytes += nt["new_nbytes"]
                out_tensors.append(nt)

            def provide_data(t, wf):
                blob = quant_blobs.get(t["name"])
                if blob is not None:
                    wf.write(blob)
                    return
                rf.seek(src["data_off"] + t["offset"])
                left = t["nbytes"]
                while left > 0:
                    chunk = rf.read(min(left, 1 << 20))
                    if not chunk:
                        raise EOFError(f"Unexpected EOF copying {t['name']}")
                    wf.write(chunk)
                    left -= len(chunk)

            write_gguf(outp, src, out_tensors, provide_data)

    # Re-open and verify written GGUF on disk: metadata, alignments, untouched sha256, Q4_K bytes.
    dst = parse_gguf(outp)
    if dst["raw_kv"] != src["raw_kv"]:
        sys.exit("FAIL: written GGUF KV metadata does not match source verbatim")
    if len(dst["tensors"]) != len(src["tensors"]):
        sys.exit("FAIL: written GGUF tensor count mismatch")
    with open(inp, "rb") as rf, open(outp, "rb") as df:
        for st_t, dt_t in zip(src["tensors"], dst["tensors"]):
            if st_t["name"] != dt_t["name"] or st_t["dims"] != dt_t["dims"]:
                sys.exit(f"FAIL: tensor descriptor mismatch for {st_t['name']}")
            if st_t["name"] in quant_blobs:
                if dt_t["type"] != GGML_Q4_K or dt_t["nbytes"] != len(quant_blobs[st_t["name"]]):
                    sys.exit(f"FAIL: Q4_K descriptor mismatch for {st_t['name']}")
                df.seek(dst["data_off"] + dt_t["offset"])
                on_disk = df.read(dt_t["nbytes"])
                if on_disk != quant_blobs[st_t["name"]]:
                    sys.exit(f"FAIL: on-disk Q4_K bytes mismatch for {st_t['name']}")
            else:
                h_src = sha256_file_slice(rf, src["data_off"] + st_t["offset"], st_t["nbytes"])
                h_dst = sha256_file_slice(df, dst["data_off"] + dt_t["offset"], dt_t["nbytes"])
                if dt_t["type"] != st_t["type"] or h_src != h_dst:
                    sys.exit(f"FAIL: untouched tensor {st_t['name']} changed on disk")

    agg_rms, agg_rel, agg_mx, agg_cos, _ = summarize_stats((tot_a2, tot_b2, tot_ab, tot_e2, tot_max, 0.0), tot_q_elems)
    dt_sec = time.time() - t_start
    print("-" * 118)
    print(f"Quantized tensors   : {len(quant_blobs)} / {len(src['tensors'])} ({old_q_bytes/1e6:.2f} MB -> {new_q_bytes/1e6:.2f} MB)")
    print(f"GPU weight bytes wb : {old_gpu_bytes/1e6:.2f} MB -> {new_gpu_bytes/1e6:.2f} MB ({100.0*(1.0 - new_gpu_bytes/old_gpu_bytes):.1f}% reduction)")
    print(f"Total GGUF on disk  : {src['file_size']/1e6:.2f} MB -> {dst['file_size']/1e6:.2f} MB (includes 135.09 MB host selector codebooks)")
    print(f"Aggregate accuracy  : rms_err={agg_rms:.6f} rel_rms={agg_rel:.5f} cos={agg_cos:.6f} max_abs={agg_mx:.5f}")
    print(f"Worst tensor cos    : {min_cos_seen:.6f} ({min_cos_name})")
    print(f"On-disk check       : PASSED (verbatim KV, aligned offsets, SHA256 verified for all untouched tensors) in {dt_sec:.2f}s")
    print(f"Wrote: {outp}")


if __name__ == "__main__":
    main()
