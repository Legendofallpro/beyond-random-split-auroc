"""Minimal read-only HDF5 reader (pure Python + numpy), enough for the UCL Shenley NetRAD release file.

Supports: superblock v0/v1, old-style groups (symbol table: B-tree v1 + local heap + SNOD), v1 object headers with
continuation blocks, contiguous / compact / chunked (B-tree v1) layouts, deflate and shuffle filters, fixed-point,
floating-point and fixed-length string datatypes, little or big endian. Anything else raises NotImplementedError.
Nothing in the file is executed. Written because the project has no h5py and installs are not allowed.

    from tools.h5min import H5File
    f = H5File(path); f.keys("/"); arr = f.read("/spectrograms/N1_P01_CL1_C01")
"""
import struct
import zlib

import numpy as np

UNDEF = 0xFFFFFFFFFFFFFFFF


class H5File:
    def __init__(self, path):
        self.f = open(path, "rb")
        head = self._at(0, 96)
        if head[:8] != b"\x89HDF\r\n\x1a\n":
            raise ValueError("not an HDF5 file")
        if head[8] not in (0, 1) or head[13] != 8 or head[14] != 8:
            raise NotImplementedError(f"superblock version {head[8]} / offset size {head[13]} not supported")
        pos = 24 + (4 if head[8] == 1 else 0)          # v1 adds indexed-storage K + reserved
        self.base = struct.unpack_from("<Q", head, pos)[0]
        root = pos + 32                                 # root group symbol table entry
        self.root_addr = struct.unpack_from("<Q", head, root + 8)[0]
        self._groups = {}

    def close(self):
        self.f.close()

    def _at(self, addr, n):
        self.f.seek(addr)
        b = self.f.read(n)
        if len(b) != n:
            raise EOFError(f"short read at {addr}")
        return b

    # ---- object headers ---------------------------------------------------------------------------
    def _messages(self, addr):
        """All (type, flags, bytes) messages of a v1 object header, following continuation blocks."""
        h = self._at(self.base + addr, 16)
        if h[0] != 1:
            raise NotImplementedError(f"object header version {h[0]} at {addr}")
        nmsg, = struct.unpack_from("<H", h, 2)
        size, = struct.unpack_from("<I", h, 8)
        blocks, out = [(self.base + addr + 16, size)], []
        while blocks and len(out) < nmsg:
            start, length = blocks.pop(0)
            buf, p = self._at(start, length), 0
            while p + 8 <= length and len(out) < nmsg:
                typ, sz, flags = struct.unpack_from("<HHB", buf, p)
                body = buf[p + 8:p + 8 + sz]
                p += 8 + sz
                if typ == 0x10:
                    off, ln = struct.unpack_from("<QQ", body, 0)
                    blocks.append((self.base + off, ln))
                out.append((typ, flags, body))
        return out

    # ---- groups -----------------------------------------------------------------------------------
    def _heap_name(self, heap_addr, off):
        h = self._at(self.base + heap_addr, 32)
        if h[:4] != b"HEAP":
            raise ValueError("bad local heap")
        seg_size, _, seg_addr = struct.unpack_from("<QQQ", h, 8)
        b = self._at(self.base + seg_addr + off, min(256, seg_size - off))
        return b.split(b"\0", 1)[0].decode("utf-8")

    def _group_entries(self, addr):
        if addr in self._groups:
            return self._groups[addr]
        stab = [b for t, _, b in self._messages(addr) if t == 0x11]
        if not stab:
            raise KeyError("object is not an old-style group")
        btree, heap = struct.unpack_from("<QQ", stab[0], 0)
        entries = {}

        def walk(node):
            h = self._at(self.base + node, 24)
            if h[:4] != b"TREE" or h[4] != 0:
                raise ValueError("bad group B-tree node")
            level, used = h[5], struct.unpack_from("<H", h, 6)[0]
            body = self._at(self.base + node + 24, (2 * used + 1) * 8)
            for i in range(used):
                child, = struct.unpack_from("<Q", body, 8 + 16 * i)
                if level > 0:
                    walk(child)
                    continue
                s = self._at(self.base + child, 8)
                if s[:4] != b"SNOD":
                    raise ValueError("bad symbol node")
                n, = struct.unpack_from("<H", s, 6)
                ent = self._at(self.base + child + 8, 40 * n)
                for k in range(n):
                    name_off, obj = struct.unpack_from("<QQ", ent, 40 * k)
                    entries[self._heap_name(heap, name_off)] = obj
        walk(btree)
        self._groups[addr] = entries
        return entries

    def _resolve(self, path):
        addr = self.root_addr
        for part in [p for p in path.split("/") if p]:
            addr = self._group_entries(addr)[part]
        return addr

    def keys(self, path="/"):
        return sorted(self._group_entries(self._resolve(path)))

    def is_group(self, path):
        return any(t == 0x11 for t, _, _ in self._messages(self._resolve(path)))

    # ---- datasets ---------------------------------------------------------------------------------
    @staticmethod
    def _dtype(body):
        cls, ver = body[0] & 0x0F, body[0] >> 4
        bits0, size = body[1], struct.unpack_from("<I", body, 4)[0]
        order = ">" if bits0 & 1 else "<"
        if cls == 0:
            return np.dtype(f"{order}{'i' if bits0 & 8 else 'u'}{size}")
        if cls == 1:
            return np.dtype(f"{order}f{size}")
        if cls == 3:
            return np.dtype(f"S{size}")
        raise NotImplementedError(f"datatype class {cls} (version {ver})")

    @staticmethod
    def _dims(body):
        ver, rank = body[0], body[1]
        off = 8 if ver == 1 else 4
        return tuple(struct.unpack_from(f"<{rank}Q", body, off)) if rank else ()

    @staticmethod
    def _filters(body):
        ver, n = body[0], body[1]
        p, out = (8 if ver == 1 else 2), []
        for _ in range(n):
            fid, = struct.unpack_from("<H", body, p); p += 2
            nlen = 0
            if ver == 1 or fid >= 256:
                nlen, = struct.unpack_from("<H", body, p); p += 2
            _, nvals = struct.unpack_from("<HH", body, p); p += 4
            p += nlen if ver != 1 else (nlen + 7) // 8 * 8
            vals = struct.unpack_from(f"<{nvals}I", body, p); p += 4 * nvals
            if ver == 1 and nvals % 2:
                p += 4
            out.append((fid, vals))
        return out

    def info(self, path):
        msgs = self._messages(self._resolve(path))
        get = lambda t: next((b for tt, _, b in msgs if tt == t), None)
        dt, ds, lay = get(0x03), get(0x01), get(0x08)
        if dt is None or ds is None or lay is None:
            raise KeyError(f"{path} is not a dataset")
        return {"dtype": self._dtype(dt), "shape": self._dims(ds), "layout": lay,
                "filters": self._filters(get(0x0B)) if get(0x0B) is not None else []}

    def read(self, path):
        d = self.info(path)
        dtype, shape, lay, filters = d["dtype"], d["shape"], d["layout"], d["filters"]
        n = int(np.prod(shape)) if shape else 1
        if lay[0] != 3:
            raise NotImplementedError(f"layout message version {lay[0]}")
        cls = lay[1]
        if cls == 0:                                                     # compact
            size, = struct.unpack_from("<H", lay, 2)
            raw = lay[4:4 + size]
        elif cls == 1:                                                   # contiguous
            addr, size = struct.unpack_from("<QQ", lay, 2)
            raw = b"" if addr == UNDEF else self._at(self.base + addr, size)
        elif cls == 2:                                                   # chunked
            return self._read_chunked(lay, dtype, shape, filters)
        else:
            raise NotImplementedError(f"layout class {cls}")
        a = np.frombuffer(raw, dtype=dtype, count=n)
        return a.reshape(shape) if shape else a[0]

    def _read_chunked(self, lay, dtype, shape, filters):
        ndim = lay[2]                                                    # rank + 1 (last = element size)
        btree, = struct.unpack_from("<Q", lay, 3)
        cdims = struct.unpack_from(f"<{ndim}I", lay, 11)[:-1]
        out = np.zeros(shape, dtype=dtype)
        if btree == UNDEF:
            return out
        rank, key_size = ndim - 1, 8 + 8 * ndim

        def walk(node):
            h = self._at(self.base + node, 24)
            if h[:4] != b"TREE" or h[4] != 1:
                raise ValueError("bad chunk B-tree node")
            level, used = h[5], struct.unpack_from("<H", h, 6)[0]
            body = self._at(self.base + node + 24, used * (key_size + 8) + key_size)
            for i in range(used):
                p = i * (key_size + 8)
                csize, mask = struct.unpack_from("<II", body, p)
                offs = struct.unpack_from(f"<{ndim}Q", body, p + 8)[:rank]
                child, = struct.unpack_from("<Q", body, p + key_size)
                if level > 0:
                    walk(child)
                    continue
                raw = self._at(self.base + child, csize)
                for k in range(len(filters) - 1, -1, -1):                # undo the pipeline in reverse order
                    if mask & (1 << k):
                        continue
                    fid = filters[k][0]
                    if fid == 1:
                        raw = zlib.decompress(raw)
                    elif fid == 2:
                        es = dtype.itemsize
                        raw = np.frombuffer(raw, np.uint8).reshape(es, -1).T.tobytes()
                    elif fid == 3:
                        raw = raw[:-4]
                    else:
                        raise NotImplementedError(f"filter {fid}")
                chunk = np.frombuffer(raw, dtype=dtype).reshape(cdims)
                sl = tuple(slice(o, min(o + c, s)) for o, c, s in zip(offs, cdims, shape))
                out[sl] = chunk[tuple(slice(0, s.stop - s.start) for s in sl)]
        walk(btree)
        return out
