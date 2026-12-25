"""Metadata safety tests use tiny synthetic archives, never allocate bomb sizes."""
import hashlib
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

from tools.archive_safety import validate_archive
from tools.dataset_audit import inventory_directory, inventory_zip
from tools.fetch_uclm import verify
from tools.uclm_manifest import from_zip


class MetadataArchive:
    def __init__(self, *members):
        self.members = members

    def infolist(self):
        return self.members


def member(name='a.txt', size=1, compressed=1):
    info = zipfile.ZipInfo(name)
    info.file_size = size
    info.compress_size = compressed
    return info


class ArchiveSafetyTests(unittest.TestCase):
    def test_safe_archive_reports_declared_metadata(self):
        info = validate_archive(MetadataArchive(member('folder/'), member('folder/a.txt', 9, 3)))
        self.assertEqual(info['member_count'], 2)
        self.assertEqual(info['total_uncompressed_bytes'], 10)
        self.assertEqual(info['max_member_uncompressed_bytes'], 9)

    def test_normalized_duplicate_paths_and_file_directory_collisions(self):
        for names in (('a.txt', './a.txt'), ('A.txt', 'a.txt'), ('a', 'a/'),
                      ('a', 'a/b.txt'), ('a/b.txt', 'a')):
            with self.subTest(names=names), self.assertRaisesRegex(ValueError, 'duplicate|collision'):
                validate_archive(MetadataArchive(*(member(n) for n in names)))

    def test_nul_drive_traversal_and_special_paths(self):
        for name in ('bad\x00.txt', '../a', 'a/../b', '/a', 'a\\b', 'C:a', 'folder/a:b'):
            with self.subTest(name=name), self.assertRaises(ValueError):
                validate_archive(MetadataArchive(member(name)))

    def test_symlink_special_encrypted_and_unsupported_members(self):
        symlink = member(); symlink.external_attr = 0o120777 << 16
        special = member(); special.external_attr = 0o010644 << 16
        encrypted = member(); encrypted.flag_bits = 1
        compression = member(); compression.compress_type = 99
        for info in (symlink, special, encrypted, compression):
            with self.subTest(info=info), self.assertRaises(ValueError):
                validate_archive(MetadataArchive(info))

    def test_declared_bomb_limits_without_payload_reads(self):
        cases = [MetadataArchive(member(size=1024**3 + 1)),
                 MetadataArchive(*(member(str(i), 800_000_000, 800_000_000) for i in range(3))),
                 MetadataArchive(member(size=1001, compressed=1)),
                 MetadataArchive(member(size=1, compressed=0)),
                 MetadataArchive(*(member(str(i)) for i in range(10001)))]
        for archive in cases:
            with self.subTest(members=len(archive.members)), self.assertRaises(ValueError):
                validate_archive(archive)

    def test_unsafe_archive_rejected_before_crc_or_annotation_reads(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td)/'unsafe.zip'
            with zipfile.ZipFile(path, 'w') as z:
                z.writestr('Handgun/s/label.json', '{}')
                z.writestr('../outside', 'x')
            with patch.object(zipfile.ZipFile, 'read', side_effect=AssertionError('payload read')), \
                 patch.object(zipfile.ZipFile, 'testzip', side_effect=AssertionError('CRC read')):
                for operation in (inventory_zip, from_zip):
                    with self.assertRaises(ValueError): operation(path)

    def test_compressed_bomb_rejected_by_inventory(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td)/'compressed.zip'
            with zipfile.ZipFile(path, 'w', compression=zipfile.ZIP_DEFLATED) as z:
                z.writestr('data.txt', b'0' * 2_000_000)
            with self.assertRaisesRegex(ValueError, 'ratio'):
                inventory_zip(path)

    def test_uclm_case_variants_do_not_overwrite_recordings(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td)/'ambiguous.zip'
            with zipfile.ZipFile(path, 'w') as z:
                z.writestr('Handgun/s/video.mp4', b'a')
                z.writestr('Handgun/s/VIDEO.MP4', b'b')
            with self.assertRaisesRegex(ValueError, 'duplicate'):
                from_zip(path)

    def test_fetch_receipt_adds_sha256_and_preflights_before_crc(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td)/'safe.zip'
            with zipfile.ZipFile(path, 'w') as z: z.writestr('safe.txt', 'ok')
            data = path.read_bytes()
            with patch('tools.fetch_uclm.PUBLISHED_MD5', hashlib.md5(data).hexdigest()):
                receipt = verify(path)
            self.assertEqual(receipt['sha256'], hashlib.sha256(data).hexdigest())
            with zipfile.ZipFile(path, 'w') as z: z.writestr('../outside', 'bad')
            with patch('tools.fetch_uclm.PUBLISHED_MD5', hashlib.md5(path.read_bytes()).hexdigest()), \
                 patch.object(zipfile.ZipFile, 'testzip', side_effect=AssertionError('CRC read')):
                with self.assertRaises(ValueError): verify(path)

    def test_directory_outside_symlink_rejected_before_probe(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)/'dataset'; root.mkdir()
            outside = Path(td)/'outside.mp4'; outside.write_bytes(b'x')
            (root/'video.mp4').symlink_to(outside)
            with patch('tools.dataset_audit.ffprobe_metadata', side_effect=AssertionError('probe')):
                with self.assertRaisesRegex(ValueError, 'outside'):
                    inventory_directory(root)

    def test_directory_internal_symlink_can_be_inventoried(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root/'original.mp4').write_bytes(b'x')
            (root/'alias.mp4').symlink_to(root/'original.mp4')
            with patch('tools.dataset_audit.ffprobe_metadata', return_value={}):
                self.assertEqual(len(inventory_directory(root)), 2)


if __name__ == '__main__': unittest.main()
