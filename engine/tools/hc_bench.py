"""hc_bench.py -- standalone check and timing of the Qwen4 HC block kernels at decode (T = 1), on random data of the
model's shape (4 streams of 2048, w_down 260 x 8192 and w_up 8192 x 256, both Q8_0):

  separate: ie_hc_combine, ie_grmsnorm, ie_gemv_q8q8 (w_down), ie_hc_silu, ie_gemv_q8q8 (w_up), ie_hc_mix
  fused:    ie_hc_norm, ie_gemv_q8q8 (w_down), ie_hc_post

  python3 tools/hc_bench.py [--hsaco build/ie_kernels.hsaco] [--iters 200] [--copies 24]

--check (always on): the fused outputs (lo_inj, res_next, xn, mixed and its Q8 copy) must equal the separate ones
bitwise. Timing: each sequence back to back on one stream, the weights rotating over --copies copies (more than the
GPU's caches hold, so they come from DRAM as in a decode step), per sequence and per kernel.
"""
import argparse
import ctypes as C
import os
import sys

import numpy as np

H = C.CDLL("amdhip64_7.dll" if os.name == "nt" else "libamdhip64.so")
N, NH, LR, ROWS_DOWN = 2048, 4, 256, 260
HCD = N * NH


def ck(e, what):
    if e:
        sys.exit("HIP error %d in %s" % (e, what))


class Buf:
    def __init__(self, data=None, nbytes=None):
        self.size = int(nbytes if nbytes is not None else data.nbytes)
        self.ptr = C.c_void_p()
        ck(H.hipMalloc(C.byref(self.ptr), C.c_size_t(self.size + 4096)), "hipMalloc")
        ck(H.hipMemset(self.ptr, 0, C.c_size_t(self.size + 4096)), "hipMemset")
        if data is not None:
            ck(H.hipMemcpy(self.ptr, data.ctypes.data_as(C.c_void_p), C.c_size_t(data.nbytes), 1), "h2d")

    def read(self, dtype, count):
        out = np.empty(count, dtype=dtype)
        ck(H.hipMemcpy(out.ctypes.data_as(C.c_void_p), self.ptr, C.c_size_t(out.nbytes), 2), "d2h")
        return out


class Args:
    def __init__(self, *vals):
        self.keep = []
        for v in vals:
            if isinstance(v, Buf):
                self.keep.append(C.c_void_p(v.ptr.value))
            elif isinstance(v, tuple):
                self.keep.append(C.c_void_p(v[0].ptr.value + v[1]))
            elif v is None:
                self.keep.append(C.c_void_p(0))
            elif isinstance(v, float):
                self.keep.append(C.c_float(v))
            else:
                self.keep.append(C.c_uint32(int(v)))
        self.arr = (C.c_void_p * len(self.keep))(*[C.cast(C.byref(k), C.c_void_p) for k in self.keep])


class Module:
    def __init__(self, path):
        self.mod = C.c_void_p()
        ck(H.hipModuleLoad(C.byref(self.mod), os.path.abspath(path).encode()), "hipModuleLoad")
        self.fn = {}

    def launch(self, name, gx, args):
        if name not in self.fn:
            f = C.c_void_p()
            ck(H.hipModuleGetFunction(C.byref(f), self.mod, name.encode()), "hipModuleGetFunction " + name)
            self.fn[name] = f
        ck(H.hipModuleLaunchKernel(self.fn[name], gx, 1, 1, 256, 1, 1, 0, None, args.arr, None), "launch " + name)


def gemv_groups(rows):
    g = (rows + 7) // 8
    return 257 if 253 <= g <= 256 else g


def q8_weights(rng, rows, nb):
    qw = rng.integers(-127, 128, size=(rows * nb * 32), dtype=np.int8)
    qs = (rng.random(rows * nb, dtype=np.float32) * 0.02 + 0.001).astype(np.float16)
    return Buf(qw), Buf(qs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hsaco", default="build/ie_kernels.hsaco")
    ap.add_argument("--iters", type=int, default=200)
    ap.add_argument("--copies", type=int, default=24)
    ap.add_argument("--flush", action="store_true", help="a large GEMV before every block (cold caches, as in decode)")
    a = ap.parse_args()
    rng = np.random.default_rng(1)
    mod = Module(a.hsaco)
    f32 = lambda n, s=1.0: Buf((rng.standard_normal(n) * s).astype(np.float32))
    acts = [(f32(HCD), f32(N), f32(HCD, 0.5), f32(LR + NH)) for _ in range(a.copies)]
    res, blk, nw, inj = acts[0]
    down = [q8_weights(rng, ROWS_DOWN, HCD // 32) for _ in range(a.copies)]
    up = [q8_weights(rng, NH * N, LR // 32) for _ in range(a.copies)]
    eps, inv = 1e-6, 1.0 / NH
    sep = dict(rn=Buf(nbytes=HCD * 4), xn=Buf(nbytes=HCD * 4), xq=Buf(nbytes=40 * HCD // 32), lo=Buf(nbytes=(LR + NH) * 4),
               ls=Buf(nbytes=LR * 4), lq=Buf(nbytes=40 * LR // 32), gate=Buf(nbytes=HCD * 4), mx=Buf(nbytes=N * 4),
               mq=Buf(nbytes=40 * N // 32))
    fus = dict(rn=Buf(nbytes=HCD * 4), xn=Buf(nbytes=HCD * 4), xq=Buf(nbytes=40 * HCD // 32), lo=Buf(nbytes=(LR + NH) * 4),
               mx=Buf(nbytes=N * 4), mq=Buf(nbytes=40 * N // 32))

    big = [q8_weights(rng, 2048, 256) for _ in range(4)] if a.flush else None  # 4 x 17.8 MB: a large GEMV between blocks
    big_x, big_y = Buf(nbytes=40 * 256), Buf(nbytes=2048 * 4)

    def flush(k):
        if big:
            mod.launch("ie_gemv_q8q8", gemv_groups(2048),
                       Args(*big[k % 4], big_x, big_y, 2048, 256, None, None, None, None, None, eps, None))

    def combine(k, b=sep):
        res, blk, nw, inj = acts[k]
        mod.launch("ie_hc_combine", (HCD + 255) // 256, Args(res, blk, (inj, LR * 4), b["rn"], N, NH, inv, 0, 0, 0, 0))

    def grmsnorm(k, b=sep):
        mod.launch("ie_grmsnorm", NH, Args(b["rn"], acts[k][2], b["xn"], b["xq"], N, NH, eps, 0, 0, 0))

    def gemv_down(k, b=sep):
        mod.launch("ie_gemv_q8q8", gemv_groups(ROWS_DOWN),
                   Args(*down[k], b["xq"], b["lo"], ROWS_DOWN, HCD // 32, None, None, None, None, None, eps, None))

    def silu(k, b=sep):
        mod.launch("ie_hc_silu", 1, Args(b["lo"], b["ls"], b["lq"], LR, inv, 0, 0, 0))

    def gemv_up(k, b=sep):
        mod.launch("ie_gemv_q8q8", gemv_groups(NH * N),
                   Args(*up[k], b["lq"], b["gate"], NH * N, LR // 32, None, None, None, None, None, eps, None))

    def mix(k, b=sep):
        mod.launch("ie_hc_mix", (N + 255) // 256, Args(b["xn"], b["gate"], b["mx"], b["mq"], N, NH, inv, 0, 0, 0, 0))

    def hc_norm(k, b=fus):
        res, blk, nw, inj = acts[k]
        mod.launch("ie_hc_norm", NH, Args(res, blk, (inj, LR * 4), inv, b["rn"], nw, b["xn"], b["xq"], eps))

    def hc_post(k, b=fus):
        mod.launch("ie_hc_post", N // 32, Args(b["lo"], inv, *up[k], b["xn"], b["mx"], b["mq"], inv, N))

    def separate(k):
        flush(k)
        for fn in (combine, grmsnorm, gemv_down, silu, gemv_up, mix):
            fn(k)

    def fused(k):
        flush(k)
        hc_norm(k)
        gemv_down(k, fus)
        hc_post(k)

    separate(0)
    fused(0)
    ck(H.hipDeviceSynchronize(), "sync")
    ok = True
    for name, dt, cnt in (("rn", np.uint32, HCD), ("xn", np.uint32, HCD), ("lo", np.uint32, LR + NH),
                          ("mx", np.uint32, N), ("mq", np.uint8, 36 * N // 32)):
        x, y = sep[name].read(dt, cnt), fus[name].read(dt, cnt)
        same = np.array_equal(x, y)
        ok &= same
        if not same:
            print("check %s: %d of %d differ" % (name, int(np.sum(x != y)), cnt))
    print("check: fused outputs bitwise equal to the separate kernels" if ok else "check: FAILED")

    e0, e1 = C.c_void_p(), C.c_void_p()
    ck(H.hipEventCreate(C.byref(e0)), "event")
    ck(H.hipEventCreate(C.byref(e1)), "event")

    def timed(fn):
        for k in range(a.copies):
            fn(k)
        ck(H.hipEventRecord(e0, None), "record")
        for i in range(a.iters):
            fn(i % a.copies)
        ck(H.hipEventRecord(e1, None), "record")
        ck(H.hipEventSynchronize(e1), "sync")
        ms = C.c_float()
        ck(H.hipEventElapsedTime(C.byref(ms), e0, e1), "elapsed")
        return ms.value * 1e3 / a.iters

    t_flush = timed(flush) if big else 0.0
    print("separate: %.1f us per HC block" % (timed(separate) - t_flush))
    print("fused:    %.1f us per HC block" % (timed(fused) - t_flush))
    if big:
        print("  (a 17.8 MB GEMV before each, %.1f us, subtracted)" % t_flush)
    for fn in (combine, grmsnorm, hc_norm, gemv_down, silu, gemv_up, mix, hc_post):
        print("  %-12s %6.1f us" % (fn.__name__, timed(lambda k: (flush(k), fn(k))) - t_flush))


if __name__ == "__main__":
    main()
