#!/usr/bin/env python3
"""Download the public UCLM research archive with publisher checksum verification.

This does NOT give commercial reuse permission. Do not place licensed data inside
repository archives. Archive is written only after MD5, bytes and ZIP integrity pass.
"""
import argparse
import hashlib
import json
import os
import tempfile
import urllib.error
import urllib.request
import zipfile
from pathlib import Path
try:
    from .archive_safety import validate_archive
except ImportError:
    from archive_safety import validate_archive

URL = 'https://zenodo.org/records/15387432/files/UCLM_Thermal_Imaging_Dataset.zip?download=1'
PUBLISHED_MD5 = '44c93594e2ecbb3db58d10dfdb7f81a5'
MAX_BYTES = 150_000_000  # hard safety limit; known published file ~59.2 MB


def verify(path: Path):
    digest = hashlib.md5()  # checksum integrity only, not security authentication
    sha256 = hashlib.sha256()
    size = 0
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024*1024), b''):
            size += len(chunk)
            if size > MAX_BYTES:
                raise ValueError('Archive larger than maximum expected size')
            digest.update(chunk)
            sha256.update(chunk)
    if digest.hexdigest().lower() != PUBLISHED_MD5:
        raise ValueError(f'Publisher MD5 mismatch: {digest.hexdigest()}')
    with zipfile.ZipFile(path) as zipf:
        archive_metadata = validate_archive(zipf)
        bad = zipf.testzip()
        if bad:
            raise ValueError(f'ZIP CRC failure in {bad}')
    return {'path': str(path), 'bytes': size, 'publisher_md5': digest.hexdigest(),
            'sha256': sha256.hexdigest(), 'archive_metadata': archive_metadata, 'zip_crc_ok': True,
            'license': 'CC BY-NC 3.0; obtain separate permission for commercial use',
            'origin': URL, 'verified_claim': 'Archive integrity only; no label/audit validation yet'}


def fetch(destination: Path, url: str = URL):
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.is_file():
        return {**verify(destination), 'already_present': True}
    fd, name = tempfile.mkstemp(prefix='.uclm-download-', suffix='.part', dir=destination.parent)
    os.close(fd)
    part = Path(name)
    try:
        request = urllib.request.Request(url, headers={'User-Agent':'ResearchArchiveAudit/0.2 (educational research)'})
        with urllib.request.urlopen(request, timeout=45) as stream, part.open('wb') as sink:
            total = 0
            for chunk in iter(lambda: stream.read(1024*1024), b''):
                total += len(chunk)
                if total > MAX_BYTES:
                    raise ValueError('Download exceeds expected size; aborting')
                sink.write(chunk)
        info = verify(part)
        part.replace(destination)
        return {**info, 'path': str(destination), 'already_present': False}
    finally:
        part.unlink(missing_ok=True)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--destination', type=Path, default=Path('data/UCLM_Thermal_Imaging_Dataset.zip'))
    ap.add_argument('--verify-only', action='store_true')
    ap.add_argument('--manifest', type=Path, default=Path('results/download_receipt.json'))
    args=ap.parse_args()
    try:
        result = verify(args.destination) if args.verify_only else fetch(args.destination)
    except (OSError, ValueError, urllib.error.URLError, zipfile.BadZipFile) as e:
        ap.exit(2, f'Dataset not obtained/verified: {e}\n')
    args.manifest.parent.mkdir(parents=True,exist_ok=True)
    args.manifest.write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result,indent=2))

if __name__=='__main__':main()
