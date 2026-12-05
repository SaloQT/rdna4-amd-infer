"""gemv_bench.py -- time ie_gemv_q8q8 (one token) on the Q8_0 matrix shapes of a Qwen4-35B-A3B decode step, with the
weights rotating over enough copies (>= 96 MB) that they come from DRAM, as in a decode step.

  python3 tools/gemv_bench.py [--hsaco build/ie_kernels.hsaco ...] [--iters 200] [--shape ROWSxCOLS ...]

Several --hsaco files: the same shapes timed with each (kernel variants built with other -D settings). Prints per
shape and file: us per launch and the weight bandwidth (rows * cols / 32 * 34 bytes).
"""
import argparse
import ctypes as C
import os
import sys

import numpy as np

H = C.CDLL("amdhip64_7.dll" if os.name == "nt" else "libamdhip64.so")
SHAPES = ["2048x4096", "260x8192", "8192x256", "1024x2048", "2048x512", "12352x2048", "9216x2048", "248320x2048"]


def ck(e, what):
    if e:
        sys.exit("HIP error %d in %s" % (e, what))


def dev(nbytes, data=None):
    p = C.c_void_p()
    ck(H.hipMalloc(C.byref(p), C.c_size_t(nbytes + 4096)), "hipMalloc")
    ck(H.hipMemset(p, 0, C.c_size_t(nbytes + 4096)), "hipMemset")
    if data is not None:
        ck(H.hipMemcpy(p, data.ctypes.data_as(C.c_void_p), C.c_size_t(data.nbytes), 1), "h2d")
    return p


def args(*vals):
    keep = []
    for v in vals:
        if isinstance(v, C.c_void_p):
            keep.append(C.c_void_p(v.value))
        elif v is None:
            keep.append(C.c_void_p(0))
        elif isinstance(v, float):
            keep.append(C.c_float(v))
        else:
            keep.append(C.c_uint32(int(v)))
    return keep, (C.c_void_p * len(keep))(*[C.cast(C.byref(k), C.c_void_p) for k in keep])


def gemv_groups(rows):
    g = (rows + 7) // 8
    return 257 if 253 <= g <= 256 else g


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hsaco", action="append")
    ap.add_argument("--iters", type=int, default=200)
    ap.add_argument("--shape", action="append")
    ap.add_argument("--kernel", action="append",
                    help="FILE:KERNEL[:R] pairs instead of --hsaco (KERNEL ie_gemv_q8q8, or ie_gemv_q8q8_tr with R rows per wave)")
    a = ap.parse_args()
    runs = []  # (label, file, kernel, rows per wave or 0, workgroup cap or 0)
    for spec in a.kernel or []:
        parts = spec.split(":")
        runs.append((spec, parts[0], parts[1], int(parts[2]) if len(parts) > 2 else 0,
                     int(parts[3]) if len(parts) > 3 else 0))
    for f in a.hsaco or ([] if runs else ["build/ie_kernels.hsaco"]):
        runs.append((os.path.basename(os.path.dirname(os.path.abspath(f))), f, "ie_gemv_q8q8", 0, 0))
    shapes = [tuple(int(x) for x in s.split("x")) for s in (a.shape or SHAPES)]
    rng = np.random.default_rng(1)
    fns = []
    mods = {}
    for label, f, kname, rpw, cap in runs:
        if f not in mods:
            mods[f] = C.c_void_p()
            ck(H.hipModuleLoad(C.byref(mods[f]), os.path.abspath(f).encode()), "hipModuleLoad " + f)
        fn = C.c_void_p()
        ck(H.hipModuleGetFunction(C.byref(fn), mods[f], kname.encode()), "hipModuleGetFunction " + kname)
        fns.append((fn, rpw, kname, cap))
    e0, e1 = C.c_void_p(), C.c_void_p()
    ck(H.hipEventCreate(C.byref(e0)), "event")
    ck(H.hipEventCreate(C.byref(e1)), "event")
    print("\n".join("[%d] %s" % (i, r[0]) for i, r in enumerate(runs)))
    print("%-14s %9s" % ("shape", "MB") + "".join("  %18s" % ("[%d]" % i) for i in range(len(runs))))
    for rows, cols in shapes:
        nb = cols // 32
        wbytes = rows * nb * 34
        copies = max(1, min(64, (96 << 20) // wbytes + 1))
        ws = []
        for _ in range(copies):
            qw = dev(rows * nb * 32, rng.integers(-127, 128, size=rows * nb * 32, dtype=np.int8))
            qs = dev(rows * nb * 2, (rng.random(rows * nb, dtype=np.float32) * 0.02).astype(np.float16))
            ws.append((qw, qs))
        xq = dev(40 * nb, rng.integers(-127, 128, size=40 * nb, dtype=np.int8))
        y = dev(rows * 4)
        line = "%-14s %9.2f" % ("%dx%d" % (rows, cols), wbytes / 1e6)
        iters = max(a.iters // max(1, wbytes >> 24), 8)
        ref = None
        for fn, rpw, kname, cap in fns:
            if kname == "ie_gemv_q8q8_x":  # (qw, qs, xq, y, rows, nb, bias, res), grid-stride, 8 * rpw rows per group
                packs = [args(qw, qs, xq, y, rows, nb, None, None) for qw, qs in ws]
                groups = (rows + 8 * rpw - 1) // (8 * rpw)
                groups = min(groups, cap) if cap else (257 if 253 <= groups <= 256 else groups)
            elif rpw:  # ie_gemv_q8q8_tr: (qw, qs, xq, y, rows, nb, bias, res, T, xs, ys, rs), 8 * rpw rows per workgroup
                packs = [args(qw, qs, xq, y, rows, nb, None, None, 1, 0, 0, 0) for qw, qs in ws]
                g = (rows + 8 * rpw - 1) // (8 * rpw)
                groups = 257 if 253 <= g <= 256 else g
            else:
                packs = [args(qw, qs, xq, y, rows, nb, None, None, None, None, None, 1e-6, None) for qw, qs in ws]
                groups = gemv_groups(rows)
            for k in range(copies):
                ck(H.hipModuleLaunchKernel(fn, groups, 1, 1, 256, 1, 1, 0, None, packs[k][1], None), "launch")
            ck(H.hipEventRecord(e0, None), "record")
            for i in range(iters):
                ck(H.hipModuleLaunchKernel(fn, groups, 1, 1, 256, 1, 1, 0, None, packs[i % copies][1], None), "launch")
            ck(H.hipEventRecord(e1, None), "record")
            ck(H.hipEventSynchronize(e1), "sync")
            ms = C.c_float()
            ck(H.hipEventElapsedTime(C.byref(ms), e0, e1), "elapsed")
            us = ms.value * 1e3 / iters
            ck(H.hipMemset(y, 0xFF, C.c_size_t(rows * 4)), "memset")
            ck(H.hipModuleLaunchKernel(fn, groups, 1, 1, 256, 1, 1, 0, None, packs[0][1], None), "launch")
            out = np.empty(rows, dtype=np.uint32)
            ck(H.hipMemcpy(out.ctypes.data_as(C.c_void_p), y, C.c_size_t(rows * 4), 2), "d2h")
            if ref is None:
                ref = out
            same = np.array_equal(out, ref)
            line += "  %8.1f us %4.0f GB/s%s" % (us, wbytes / us / 1e3, "" if same else " DIFF(%d)" % int(np.sum(out != ref)))
        print(line)
        for qw, qs in ws:
            H.hipFree(qw), H.hipFree(qs)
        H.hipFree(xq), H.hipFree(y)


if __name__ == "__main__":
    main()
