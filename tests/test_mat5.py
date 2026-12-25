"""Tests for tools/mat5.py using synthetic MAT-v5 byte strings built here (no scipy)."""
import struct
import sys
import tempfile
import unittest
import zlib
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from tools import mat5  # noqa: E402

MI = {"i1": 1, "u1": 2, "i2": 3, "u2": 4, "i4": 5, "u4": 6, "f4": 7, "f8": 9, "i8": 12, "u8": 13}
CLS = {"f8": 6, "f4": 7, "i1": 8, "u1": 9, "i2": 10, "u2": 11, "i4": 12, "u4": 13, "i8": 14, "u8": 15}


def pad8(b):
    return b + b"\x00" * (-len(b) % 8)


def elem(typ, payload, bo="<", allow_small=True):
    """One data element; uses the 8-byte small-element form when payload <= 4 bytes."""
    n = len(payload)
    if allow_small and n <= 4 and n > 0:
        w = (n << 16) | typ
        return struct.pack(bo + "I", w) + payload + b"\x00" * (4 - n)
    return struct.pack(bo + "II", typ, n) + pad8(payload)


def matrix(name, arr, bo="<", store_as=None, small_names=True, force_class=None, complex_=None):
    arr = np.asarray(arr)
    is_c = np.iscomplexobj(arr) if complex_ is None else complex_
    base = arr.real.dtype.str[1:] if is_c else arr.dtype.str[1:]
    base = base.replace("c8", "f4").replace("c16", "f8")
    cls = force_class or CLS[base]
    flags = cls | (0x0800 if is_c else 0)
    body = elem(6, struct.pack(bo + "II", flags, 0), bo, allow_small=False)
    body += elem(5, struct.pack(bo + "%di" % arr.ndim, *arr.shape), bo, allow_small=False)
    body += elem(1, name.encode(), bo, allow_small=small_names)
    st = store_as or base
    order = arr.flatten(order="F")  # MATLAB column-major
    re_ = order.real if is_c else order
    body += elem(MI[st], np.ascontiguousarray(re_).astype(np.dtype(bo + st)).tobytes(), bo, allow_small=False)
    if is_c:
        body += elem(MI[st], np.ascontiguousarray(order.imag).astype(np.dtype(bo + st)).tobytes(), bo,
                     allow_small=False)
    return struct.pack(bo + "II", 14, len(body)) + body


def header(bo="<"):
    text = b"MATLAB 5.0 MAT-file, synthetic test"
    text = text + b" " * (116 - len(text)) + b"\x00" * 8
    ver = struct.pack(bo + "H", 0x0100)
    endian = b"IM" if bo == "<" else b"MI"
    if bo == "<":
        return text + ver + endian
    return text + ver + endian


def compressed(mat_bytes, bo="<"):
    z = zlib.compress(mat_bytes)
    return struct.pack(bo + "II", 15, len(z)) + z


class RoundTrip(unittest.TestCase):
    def test_real_double_2d_column_major(self):
        a = np.arange(12, dtype="f8").reshape(3, 4)
        got = mat5.read_array(header() + matrix("A", a))
        self.assertEqual(got.shape, (3, 4))
        np.testing.assert_array_equal(got, a)

    def test_order_is_column_major_in_raw_bytes(self):
        # MATLAB [1 2 3; 4 5 6] is stored 1 4 2 5 3 6
        raw = header()
        body = (elem(6, struct.pack("<II", 6, 0), allow_small=False) + elem(5, struct.pack("<2i", 2, 3), allow_small=False)
                + elem(1, b"M") + elem(9, np.array([1, 4, 2, 5, 3, 6], "<f8").tobytes(), allow_small=False))
        raw += struct.pack("<II", 14, len(body)) + body
        got = mat5.read_array(raw)
        np.testing.assert_array_equal(got, [[1, 2, 3], [4, 5, 6]])

    def test_4d_complex_single_compressed_matches_adc_layout(self):
        rng = np.random.default_rng(0)
        shape = (8, 5, 4, 3)  # samples x chirps x rx x tx, a miniature of [256,61,16,12]
        a = (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)).astype("c8")
        raw = header() + compressed(matrix("adcData", a))
        got = mat5.read_array(raw, "adcData")
        self.assertEqual(got.shape, shape)
        self.assertEqual(got.dtype, np.complex64)
        np.testing.assert_array_equal(got, a)
        self.assertTrue(got.flags.f_contiguous)
        # element addressing must follow MATLAB (first index fastest)
        self.assertEqual(got[1, 2, 3, 1], a[1, 2, 3, 1])

    def test_uncompressed_complex_double(self):
        a = np.array([[1 + 2j, 3 - 1j], [0.5j, -4]], dtype="c16")
        got = mat5.read_array(header() + matrix("z", a))
        self.assertEqual(got.dtype, np.complex128)
        np.testing.assert_array_equal(got, a)

    def test_small_element_name_and_long_name(self):
        for name in ("a", "abcd", "abcde", "adcData_long_name"):
            for small in (True, False):
                a = np.arange(6, dtype="f4").reshape(2, 3)
                got = mat5.read_mat(header() + compressed(matrix(name, a, small_names=small)))
                self.assertEqual(list(got), [name])
                np.testing.assert_array_equal(got[name], a)

    def test_small_data_element_payload(self):
        # a 1x1 int16 scalar's data (2 bytes) is stored in the small element format
        body = (elem(6, struct.pack("<II", CLS["i2"], 0), allow_small=False)
                + elem(5, struct.pack("<2i", 1, 1), allow_small=False)
                + elem(1, b"s") + elem(3, struct.pack("<h", -7)))
        raw = header() + struct.pack("<II", 14, len(body)) + body
        got = mat5.read_array(raw)
        self.assertEqual(got.shape, (1, 1))
        self.assertEqual(int(got[0, 0]), -7)

    def test_integer_classes_and_storage_type_downcast(self):
        a = np.array([[1, 2, 3], [4, 5, 250]], dtype="u1")
        got = mat5.read_array(header() + matrix("u", a))
        self.assertEqual(got.dtype, np.uint8)
        np.testing.assert_array_equal(got, a)
        # MATLAB may store a double array's values as miUINT8; class stays double
        d = np.array([[1.0, 2.0], [3.0, 4.0]])
        raw = header() + matrix("d", d, store_as="u1", force_class=6)
        got = mat5.read_array(raw)
        self.assertEqual(got.dtype, np.float64)
        np.testing.assert_array_equal(got, d)

    def test_big_endian(self):
        a = (np.arange(6) + 1j * np.arange(6)[::-1]).astype("c8").reshape(2, 3)
        got = mat5.read_array(header(">") + matrix("big", a, bo=">"))
        np.testing.assert_array_equal(got, a)
        self.assertEqual(got.dtype.byteorder in ("=", "|"), True)

    def test_multiple_variables_mixed_compression_and_names_filter(self):
        a = np.arange(4.0).reshape(2, 2)
        b = np.arange(6, dtype="f4").reshape(3, 2) * 2
        raw = header() + matrix("a", a) + compressed(matrix("bb", b))
        d = mat5.read_mat(raw)
        self.assertEqual(sorted(d), ["a", "bb"])
        np.testing.assert_array_equal(d["bb"], b)
        self.assertEqual(list(mat5.read_mat(raw, names=["bb"])), ["bb"])
        with self.assertRaises(KeyError):
            mat5.read_array(raw, "nope")
        with self.assertRaises(mat5.MatError):
            mat5.read_array(raw)  # ambiguous

    def test_empty_array(self):
        a = np.zeros((0, 3))
        body = (elem(6, struct.pack("<II", 6, 0), allow_small=False) + elem(5, struct.pack("<2i", 0, 3), allow_small=False)
                + elem(1, b"e") + struct.pack("<II", 9, 0))
        got = mat5.read_array(header() + struct.pack("<II", 14, len(body)) + body)
        self.assertEqual(got.shape, a.shape)

    def test_path_input(self):
        a = np.arange(6, dtype="f8").reshape(2, 3)
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "x.mat"
            p.write_bytes(header() + compressed(matrix("A", a)))
            np.testing.assert_array_equal(mat5.read_array(p), a)
            np.testing.assert_array_equal(mat5.read_array(str(p)), a)


class Rejections(unittest.TestCase):
    def test_short_and_bad_header(self):
        with self.assertRaises(mat5.MatError):
            mat5.read_mat(b"short")
        with self.assertRaises(mat5.MatError):
            mat5.read_mat(b"x" * 116 + b"\x00\x01XX" + b"\x00" * 8)

    def test_v73_hdf5_rejected(self):
        raw = b"MATLAB 7.3 MAT-file".ljust(116, b" ") + b"\x00" * 8 + struct.pack("<H", 0x0200) + b"IM"
        with self.assertRaises(mat5.MatUnsupported):
            mat5.read_mat(raw)

    def test_truncated_zlib(self):
        a = np.arange(1000.0).reshape(10, 100)
        raw = header() + compressed(matrix("A", a))
        cut = raw[:-20]
        # fix the element length so truncation is inside the zlib stream
        n = len(cut) - 128 - 8
        cut = cut[:132] + struct.pack("<I", n) + cut[136:]
        with self.assertRaises(mat5.MatError):
            mat5.read_mat(cut)

    def test_dims_do_not_match_data(self):
        a = np.arange(6.0).reshape(2, 3)
        raw = bytearray(header() + matrix("A", a))
        # dims subelement starts after 128 hdr + 8 matrix tag + 16 flags element + 8 dims tag
        off = 128 + 8 + 16 + 8
        raw[off:off + 8] = struct.pack("<2i", 4, 3)
        with self.assertRaises(mat5.MatError):
            mat5.read_mat(bytes(raw))

    def test_decompression_cap(self):
        a = np.zeros((1000, 100))
        raw = header() + compressed(matrix("A", a))
        with self.assertRaises(mat5.MatError):
            mat5.read_mat(raw, max_bytes=1000)

    def test_unsupported_class_skipped_or_raised(self):
        # char array: class 4
        body = (elem(6, struct.pack("<II", 4, 0), allow_small=False) + elem(5, struct.pack("<2i", 1, 2), allow_small=False)
                + elem(1, b"c") + elem(4, struct.pack("<2H", 104, 105)))
        char = struct.pack("<II", 14, len(body)) + body
        good = matrix("g", np.ones((2, 2)))
        d = mat5.read_mat(header() + char + good)
        self.assertEqual(list(d), ["g"])
        with self.assertRaises(mat5.MatUnsupported):
            mat5.read_mat(header() + char, skip_unsupported=False)


if __name__ == "__main__":
    unittest.main()
