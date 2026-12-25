"""Minimal MAT-v5 reader for .fig files (struct/cell/numeric/char), pure parsing, no code execution.
Collects every numeric array with its field path."""
import struct, zlib, sys
import numpy as np
T = {1:'i1',2:'u1',3:'i2',4:'u2',5:'i4',6:'u4',7:'f4',9:'f8',12:'i8',13:'u8'}
def tag(b, p):
    t, n = struct.unpack_from('<II', b, p)
    if t >> 16:  # small element
        return t & 0xFFFF, t >> 16, p + 4, p + 8
    return t, n, p + 8, p + 8 + ((n + 7) // 8) * 8
def matrix(b, s, e, path, out):
    p = s
    t, n, d, p = tag(b, p); flags = struct.unpack_from('<I', b, d)[0]; cls = flags & 0xFF; cx = bool(flags & 0x800)
    t, n, d, p = tag(b, p); dims = struct.unpack_from('<%di' % (n // 4), b, d)
    t, n, d, p = tag(b, p); name = b[d:d+n].decode('latin1')
    if cls == 2:  # struct
        t, n, d, p = tag(b, p); fl = struct.unpack_from('<i', b, d)[0]
        t, n, d, p = tag(b, p); names = [b[d+i*fl:d+(i+1)*fl].split(b'\0')[0].decode('latin1') for i in range(n // fl)]
        cnt = int(np.prod(dims))
        for k in range(cnt):
            for f in names:
                t, n, d, p2 = tag(b, p)
                if t == 14 and n: matrix(b, d, d + n, f"{path}[{k}].{f}", out)
                p = p2
    elif cls == 1:  # cell
        for k in range(int(np.prod(dims))):
            t, n, d, p2 = tag(b, p)
            if t == 14 and n: matrix(b, d, d + n, f"{path}{{{k}}}", out)
            p = p2
    elif cls == 4:  # char
        t, n, d, p = tag(b, p)
        if t in (16, 2, 1): txt = b[d:d+n].decode('utf-8', 'replace')
        else:
            dt = T.get(t, 'u2'); sz = np.dtype(dt).itemsize
            txt = ''.join(chr(int(c)) for c in np.frombuffer(b[d:d + n - n % sz], dtype='<' + dt) if c)
        out.append((path, 'char', txt.replace('\0', '')))
    elif cls in (6,7,8,9,10,11,12,13,14,15):
        t, n, d, p = tag(b, p)
        if t in T:
            a = np.frombuffer(b[d:d+n], dtype='<' + T[t]).astype(float)
            if a.size == int(np.prod(dims)): a = a.reshape(dims[::-1]).T
            out.append((path, 'num', a))
def read_fig(fn):
    b = open(fn, 'rb').read(); p = 128; out = []
    while p < len(b):
        t, n = struct.unpack_from('<II', b, p); d = p + 8; p = d + n
        if t == 15: raw = zlib.decompress(b[d:d+n]); tt, nn = struct.unpack_from('<II', raw, 0); matrix(raw, 8, 8 + nn, 'fig', out)
        elif t == 14: matrix(b, d, d + n, 'fig', out)
    return out
if __name__ == '__main__':
    out = read_fig(sys.argv[1])
    for path, kind, v in out:
        if kind == 'num' and v.size > 50: print(path, v.shape, float(v.min()), float(v.max()))
        elif kind == 'char' and any(k in path for k in ('String','Label','Title','XLabel','YLabel')) and v: print(path, repr(v[:80]))
