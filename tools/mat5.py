#!/usr/bin/env python3
"""Minimal MATLAB Level-5 (v5/v6/v7, non-HDF5) reader for numeric arrays.

Scope (deliberately narrow): top-level numeric matrices, real or complex, in the
classes double/single/int8..uint64, stored either plain (miMATRIX) or zlib
compressed (miCOMPRESSED). Output arrays have MATLAB's shape and are returned as
Fortran-ordered numpy arrays (MATLAB is column-major: the FIRST index is fastest in
memory, so ``a[i, j, ...]`` here is exactly ``A(i+1, j+1, ...)`` in MATLAB).

Not supported (raises ``MatUnsupported`` or is skipped): cell, struct, object,
char, sparse, function handles, MATLAB v7.3 (HDF5), N-d logical/char.

Input is treated as untrusted: sizes are validated against the buffer, and the
decompressed size of any compressed element is capped (``max_bytes``).

Only numpy and the standard library are used.
"""
import os
import struct
import zlib

import numpy as np

# Data types (matlab_mat_file_format, Table 1-1)
miINT8, miUINT8, miINT16, miUINT16, miINT32, miUINT32 = 1, 2, 3, 4, 5, 6
miSINGLE, miDOUBLE, miINT64, miUINT64, miMATRIX, miCOMPRESSED = 7, 9, 12, 13, 14, 15
miUTF8, miUTF16, miUTF32 = 16, 17, 18

_TYPE_TO_NP = {
    miINT8: "i1", miUINT8: "u1", miINT16: "i2", miUINT16: "u2", miINT32: "i4", miUINT32: "u4",
    miSINGLE: "f4", miDOUBLE: "f8", miINT64: "i8", miUINT64: "u8",
}

# Array classes (mxCLASS)
_CLASS_TO_NP = {6: "f8", 7: "f4", 8: "i1", 9: "u1", 10: "i2", 11: "u2", 12: "i4", 13: "u4", 14: "i8", 15: "u8"}
_UNSUPPORTED_CLASSES = {1: "cell", 2: "struct", 3: "object", 4: "char", 5: "sparse"}

DEFAULT_MAX_BYTES = 1 << 30  # cap on one decompressed element


class MatError(ValueError):
    """Malformed or truncated MAT-file."""


class MatUnsupported(MatError):
    """Valid MAT-file feature outside this reader's scope."""


def _parse_header(buf):
    if len(buf) < 128:
        raise MatError("file shorter than the 128-byte MAT header")
    text = bytes(buf[:116])
    if text.startswith(b"MATLAB 7.3"):
        raise MatUnsupported("MATLAB v7.3 (HDF5) files are not supported")
    version, endian = struct.unpack("<H2s", bytes(buf[124:128]))
    if endian == b"IM":
        bo = "<"
    elif endian == b"MI":
        bo = ">"
        version = struct.unpack(">H", bytes(buf[124:126]))[0]
    else:
        raise MatError(f"bad endian indicator {endian!r}")
    if version != 0x0100:
        raise MatUnsupported(f"unsupported MAT version 0x{version:04x}")
    return bo, text.rstrip(b"\x00 ").decode("latin-1")


def _read_tag(buf, pos, bo, end):
    """Return (dtype_code, nbytes, data_start, next_pos) for the element tag at ``pos``."""
    if pos + 8 > end:
        raise MatError("truncated element tag")
    w0, w1 = struct.unpack_from(bo + "II", buf, pos)
    upper = (w0 >> 16) & 0xFFFF
    if upper:  # small data element format: 2-byte nbytes in upper half, type in lower half
        # In the stream, little-endian bytes are [type(2) nbytes(2)]; big-endian [nbytes(2) type(2)].
        typ, nbytes = w0 & 0xFFFF, upper
        if nbytes > 4:
            raise MatError("small element with nbytes > 4")
        return typ, nbytes, pos + 4, pos + 8
    typ, nbytes = w0, w1
    start = pos + 8
    if typ == miCOMPRESSED:
        nxt = start + nbytes
    else:
        nxt = start + ((nbytes + 7) // 8) * 8
        if nxt > end and start + nbytes <= end:  # tolerate missing final padding
            nxt = end
    if start + nbytes > end:
        raise MatError("element extends past end of buffer")
    return typ, nbytes, start, nxt


def _numeric(buf, start, nbytes, typ, bo):
    if typ not in _TYPE_TO_NP:
        raise MatError(f"unexpected numeric storage type {typ}")
    dt = np.dtype(bo + _TYPE_TO_NP[typ])
    if nbytes % dt.itemsize:
        raise MatError("numeric element size not a multiple of its item size")
    return np.frombuffer(buf, dtype=dt, count=nbytes // dt.itemsize, offset=start)


def _parse_matrix(buf, start, nbytes, bo):
    """Parse the body of a miMATRIX element; return (name, ndarray)."""
    end = start + nbytes
    pos = start
    typ, n, s, pos = _read_tag(buf, pos, bo, end)
    if typ != miUINT32 or n < 8:
        raise MatError("missing array-flags subelement")
    flags, _ = struct.unpack_from(bo + "II", buf, s)
    mclass = flags & 0xFF
    is_complex = bool(flags & 0x0800)  # flags byte 2: complex 0x08, global 0x04, logical 0x02
    if mclass in _UNSUPPORTED_CLASSES:
        # still need the name to report it
        typ, n, s, pos = _read_tag(buf, pos, bo, end)
        typ, n, s, pos = _read_tag(buf, pos, bo, end)
        name = bytes(buf[s:s + n]).decode("latin-1")
        raise MatUnsupported(f"variable {name!r}: class '{_UNSUPPORTED_CLASSES[mclass]}' is not supported")
    if mclass not in _CLASS_TO_NP:
        raise MatUnsupported(f"unsupported array class {mclass}")

    typ, n, s, pos = _read_tag(buf, pos, bo, end)
    if typ != miINT32 or n < 8 or n % 4:
        raise MatError("bad dimensions subelement")
    dims = tuple(int(d) for d in np.frombuffer(buf, dtype=bo + "i4", count=n // 4, offset=s))
    if any(d < 0 for d in dims):
        raise MatError(f"negative dimension in {dims}")
    count = 1
    for d in dims:
        count *= d

    typ, n, s, pos = _read_tag(buf, pos, bo, end)
    if typ not in (miINT8, miUTF8):
        raise MatError("bad array-name subelement")
    name = bytes(buf[s:s + n]).decode("utf-8", "replace")

    out_dt = np.dtype(_CLASS_TO_NP[mclass])
    typ, n, s, pos = _read_tag(buf, pos, bo, end)
    real = _numeric(buf, s, n, typ, bo)
    if real.size != count:
        raise MatError(f"{name!r}: real part has {real.size} values, dims {dims} need {count}")
    imag = None
    if is_complex:
        typ, n, s, pos = _read_tag(buf, pos, bo, end)
        imag = _numeric(buf, s, n, typ, bo)
        if imag.size != count:
            raise MatError(f"{name!r}: imaginary part has {imag.size} values, need {count}")

    if is_complex:
        cdt = np.result_type(out_dt, np.complex64)
        flat = np.empty(count, dtype=cdt)
        flat.real = real
        flat.imag = imag
    else:
        flat = real.astype(out_dt.newbyteorder("="), copy=False) if real.dtype != out_dt else real
        if flat.dtype.byteorder not in ("=", "|"):
            flat = flat.astype(flat.dtype.newbyteorder("="))
    arr = flat.reshape(dims, order="F")  # MATLAB column-major
    return name, arr


def _iter_top_level(buf, bo, max_bytes):
    pos, end = 128, len(buf)
    while pos < end:
        if end - pos < 8:
            if bytes(buf[pos:end]).strip(b"\x00"):
                raise MatError("trailing garbage after last element")
            break
        typ, nbytes, start, nxt = _read_tag(buf, pos, bo, end)
        if typ == miCOMPRESSED:
            d = zlib.decompressobj()
            inner = d.decompress(bytes(buf[start:start + nbytes]), max_bytes + 1)
            if len(inner) > max_bytes or d.unconsumed_tail:
                raise MatError(f"decompressed element exceeds max_bytes={max_bytes}")
            if not d.eof:
                raise MatError("truncated zlib stream")
            ityp, inb, istart, _ = _read_tag(inner, 0, bo, len(inner))
            yield ityp, inner, istart, inb
        else:
            yield typ, buf, start, nbytes
        pos = nxt


def read_mat(source, names=None, skip_unsupported=True, max_bytes=DEFAULT_MAX_BYTES):
    """Read numeric variables from a MAT-v5 file.

    ``source``: bytes-like or a path. ``names``: optional iterable restricting which
    variables are returned (others are parsed for validation but dropped). Variables whose
    class is outside scope are skipped when ``skip_unsupported`` else raise
    ``MatUnsupported``. Returns ``{name: ndarray}``.
    """
    if isinstance(source, (str, os.PathLike)):
        with open(source, "rb") as f:
            source = f.read()
    buf = source if isinstance(source, (bytes, bytearray, memoryview)) else bytes(source)
    bo, _ = _parse_header(buf)
    want = None if names is None else set(names)
    out = {}
    for typ, b, start, nbytes in _iter_top_level(buf, bo, max_bytes):
        if typ != miMATRIX:
            continue  # ignore non-matrix top-level elements
        try:
            name, arr = _parse_matrix(b, start, nbytes, bo)
        except MatUnsupported:
            if skip_unsupported:
                continue
            raise
        if want is None or name in want:
            out[name] = arr
    return out


def read_array(source, name=None, **kw):
    """Read one variable (the only one if ``name`` is None)."""
    d = read_mat(source, names=None if name is None else [name], **kw)
    if name is None:
        if len(d) != 1:
            raise MatError(f"expected exactly one numeric variable, found {sorted(d)}")
        return next(iter(d.values()))
    if name not in d:
        raise KeyError(name)
    return d[name]


__all__ = ["read_mat", "read_array", "MatError", "MatUnsupported"]
