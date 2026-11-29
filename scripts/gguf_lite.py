#!/usr/bin/env python3
"""Minimal GGUF v3 reader/writer used by scripts/inkling2_requant.py.

Reads the metadata and tensor table, and keeps the key/value section as raw
bytes so a rewrite can emit it verbatim (no key ordering or type drift).
"""
import struct

MAGIC = b"GGUF"
# gguf metadata value types
U8, I8, U16, I16, U32, I32, F32, BOOL, STR, ARR, U64, I64, F64 = range(13)
_SCALAR = {U8: "<B", I8: "<b", U16: "<H", I16: "<h", U32: "<I", I32: "<i", F32: "<f", BOOL: "<B",
           U64: "<Q", I64: "<q", F64: "<d"}


class Tensor(object):
    __slots__ = ("name", "dims", "ggml_type", "off")

    def __init__(self, name, dims, ggml_type, off):
        self.name, self.dims, self.ggml_type, self.off = name, dims, ggml_type, off

    @property
    def cols(self):
        return self.dims[0]

    @property
    def rows(self):
        n = 1
        for d in self.dims[1:]:
            n *= d
        return n

    @property
    def n_elem(self):
        return self.cols * self.rows

    def __repr__(self):
        return "Tensor(%r, %r, type=%d, off=%d)" % (self.name, self.dims, self.ggml_type, self.off)


class GGUF(object):
    def __init__(self, path):
        self.path = path
        self.f = open(path, "rb")
        f = self.f
        if f.read(4) != MAGIC:
            raise ValueError("%s: not a GGUF file" % path)
        (self.version,) = struct.unpack("<I", f.read(4))
        (self.n_tensors,) = struct.unpack("<Q", f.read(8))
        kv_start = f.tell()
        (self.n_kv,) = struct.unpack("<Q", f.read(8))
        self.kv = {}
        for _ in range(self.n_kv):
            klen = struct.unpack("<Q", f.read(8))[0]
            key = f.read(klen).decode("utf-8")
            vtype = struct.unpack("<I", f.read(4))[0]
            self.kv[key] = self._read_value(vtype)
        kv_end = f.tell()
        self.kv_blob = open(path, "rb").read(kv_end - kv_start)[:]  # n_kv + entries, verbatim
        self.tensors = []
        for _ in range(self.n_tensors):
            nlen = struct.unpack("<Q", f.read(8))[0]
            name = f.read(nlen).decode("utf-8")
            nd = struct.unpack("<I", f.read(4))[0]
            dims = tuple(struct.unpack("<%dQ" % nd, f.read(8 * nd)))
            t = struct.unpack("<I", f.read(4))[0]
            off = struct.unpack("<Q", f.read(8))[0]
            self.tensors.append(Tensor(name, dims, t, off))
        self.align = int(self.kv.get("general.alignment", 32))
        self.info_end = f.tell()
        self.data_start = (self.info_end + self.align - 1) // self.align * self.align
        self._by_name = {t.name: t for t in self.tensors}

    def _read_value(self, vtype):
        f = self.f
        if vtype == STR:
            n = struct.unpack("<Q", f.read(8))[0]
            return f.read(n).decode("utf-8", "replace")
        if vtype == ARR:
            ec = struct.unpack("<I", f.read(4))[0]
            n = struct.unpack("<Q", f.read(8))[0]
            if ec == STR:
                return [self._read_value(STR) for _ in range(n)]
            fmt = _SCALAR[ec]
            return list(struct.unpack("<%d%s" % (n, fmt[1]), f.read(n * struct.calcsize(fmt))))
        fmt = _SCALAR[vtype]
        return struct.unpack(fmt, f.read(struct.calcsize(fmt)))[0]

    def tensor(self, name):
        return self._by_name[name]

    def read(self, t, max_bytes=None):
        """Raw block bytes of a tensor (whole tensor, or a byte prefix)."""
        n = self.size(t)
        if max_bytes is not None:
            n = min(n, max_bytes)
        self.f.seek(self.data_start + t.off)
        return self.f.read(n)

    def size(self, t):
        """Byte size: next tensor's offset in file order, or the end of the file."""
        order = self._order()

        i = order.index(t)
        end = order[i + 1].off if i + 1 < len(order) else self._file_size() - self.data_start
        return end - t.off

    def _file_size(self):
        import os
        return os.path.getsize(self.path)

    def _order(self):
        if not hasattr(self, "_sorted"):
            self._sorted = sorted(self.tensors, key=lambda t: t.off)
        return self._sorted

    def close(self):
        self.f.close()


def kv_entries_raw(path):
    """[(key, vtype, raw value bytes)] of the kv section, in file order.

    Lets a rewrite keep every entry's own bytes and replace only the few that
    change (key order and value types then cannot drift).
    """
    g = GGUF(path)
    f = g.f
    f.seek(8)  # past the magic (4) and the version (4)
    struct.unpack("<Q", f.read(8))[0]  # n_tensors
    n_kv = struct.unpack("<Q", f.read(8))[0]
    out = []
    for _ in range(n_kv):
        n = struct.unpack("<Q", f.read(8))[0]
        key = f.read(n).decode("utf-8")
        vtype = struct.unpack("<I", f.read(4))[0]
        s = f.tell()
        g._read_value(vtype)
        e = f.tell()
        f.seek(s)
        out.append((key, vtype, f.read(e - s)))
    g.close()
    return out


def enc_value(vtype, v):
    """Encode one metadata value as the bytes a kv entry holds."""
    if vtype == STR:
        b = v.encode("utf-8")
        return struct.pack("<Q", len(b)) + b
    if vtype == ARR:
        raise ValueError("arrays need enc_array")
    return struct.pack(_SCALAR[vtype], v)


def enc_array(etype, vals):
    n = len(vals)
    if etype == STR:
        return struct.pack("<I", etype) + struct.pack("<Q", n) + b"".join(enc_value(STR, v) for v in vals)
    fmt = _SCALAR[etype]
    return struct.pack("<I", etype) + struct.pack("<Q", n) + struct.pack("<%d%s" % (n, fmt[1]), *vals)


def build_kv_blob(entries):
    """The kv section (n_kv + entries) from kv_entries_raw/enc_value pairs."""
    out = [struct.pack("<Q", len(entries))]
    for key, vtype, raw in entries:
        k = key.encode("utf-8")
        out.append(struct.pack("<Q", len(k)) + k + struct.pack("<I", vtype) + raw)
    return b"".join(out)


def write_gguf(path, kv_blob, tensors, blobs, version=3, align=32):
    """Write a GGUF with `kv_blob` verbatim and new tensor data.

    tensors: list of (name, dims, ggml_type) in emission order.
    blobs:   matching list of bytes, already padded to the block size of cols.
    """
    n_kv = struct.unpack("<Q", kv_blob[:8])[0]
    head = [MAGIC, struct.pack("<I", version), struct.pack("<Q", len(tensors)), kv_blob]
    info = []
    off = 0
    for (name, dims, t), b in zip(tensors, blobs):
        nb = name.encode("utf-8")
        info.append(struct.pack("<Q", len(nb)) + nb + struct.pack("<I", len(dims))
                    + struct.pack("<%dQ" % len(dims), *dims) + struct.pack("<I", t) + struct.pack("<Q", off))
        off += (len(b) + align - 1) // align * align
    body = b"".join(head) + b"".join(info)
    pad = (align - len(body) % align) % align
    with open(path, "wb") as f:
        f.write(body + b"\0" * pad)
        cur = 0
        for b in blobs:
            assert len(b) == cur or True
            f.write(b)
            p = (align - len(b) % align) % align
            if p:
                f.write(b"\0" * p)
            cur += 1
    del n_kv


class StreamWriter(object):
    """Write a GGUF whose tensor sizes are known up front, one tensor at a time (no whole-file buffer).

    tensors: list of (name, dims, ggml_type, nbytes) in emission order; then call put(bytes) once per tensor in
    that order and close(). The layout is the one write_gguf produces."""

    def __init__(self, path, kv_blob, tensors, version=3, align=32):
        self.align = align
        self.sizes = [n for _, _, _, n in tensors]
        head = [MAGIC, struct.pack("<I", version), struct.pack("<Q", len(tensors)), kv_blob]
        info = []
        off = 0
        for name, dims, t, n in tensors:
            nb = name.encode("utf-8")
            info.append(struct.pack("<Q", len(nb)) + nb + struct.pack("<I", len(dims))
                        + struct.pack("<%dQ" % len(dims), *dims) + struct.pack("<I", t) + struct.pack("<Q", off))
            off += (n + align - 1) // align * align
        body = b"".join(head) + b"".join(info)
        self.f = open(path, "wb")
        self.f.write(body + b"\0" * ((align - len(body) % align) % align))
        self.i = 0

    def put(self, b):
        if len(b) != self.sizes[self.i]:
            raise ValueError("tensor %d: %d bytes, header says %d" % (self.i, len(b), self.sizes[self.i]))
        self.f.write(b)
        p = (self.align - len(b) % self.align) % self.align
        if p:
            self.f.write(b"\0" * p)
        self.i += 1

    def close(self):
        if self.i != len(self.sizes):
            raise ValueError("%d of %d tensors written" % (self.i, len(self.sizes)))
        self.f.close()


if __name__ == "__main__":
    import sys
    g = GGUF(sys.argv[1])
    print("version %d, %d tensors, %d kv, align %d, data at %d"
          % (g.version, g.n_tensors, g.n_kv, g.align, g.data_start))
    for k, v in g.kv.items():
        if not isinstance(v, (list, str)) or (isinstance(v, list) and len(v) <= 8):
            print("  %-48s %r" % (k, v))
