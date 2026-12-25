"""Shared, metadata-only ZIP preflight. Never extracts or reads member payloads.

Limits bound the subsequent standard-library CRC/annotation reads. They are
declared-size checks, not a substitute for CRC validation or a sandbox against
concurrent filesystem changes. Case/Unicode aliases are rejected for portability.
"""
import stat
import unicodedata
import zipfile

MAX_MEMBERS = 10_000
MAX_TOTAL_UNCOMPRESSED = 2 * 1024**3
MAX_MEMBER_UNCOMPRESSED = 1024**3
MAX_EXPANSION_RATIO = 1000
SUPPORTED_COMPRESSION = {
    zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED, zipfile.ZIP_BZIP2, zipfile.ZIP_LZMA,
}


def validate_archive(zipf, max_members=MAX_MEMBERS):
    """Reject unsafe/ambiguous members before payload access; return size metadata.

    Accepts an open ``zipfile.ZipFile``. All tools must call this before ``read``
    or ``testzip``. No extraction is necessary for inventory or manifests.
    """
    members = zipf.infolist()
    if len(members) > max_members:
        raise ValueError(f'ZIP member count exceeds {max_members}')
    explicit = {}
    directories = set()
    files = set()
    total = compressed = maximum = 0
    max_ratio = 0.0
    directory_count = 0
    for info in members:
        # ZipInfo.filename truncates at NUL; inspect the original spelling too.
        name = info.orig_filename
        if not name or any(ord(c) < 32 or ord(c) == 127 for c in name):
            raise ValueError(f'Unsafe ZIP member path (empty/control/NUL): {name!r}')
        if name.startswith('/') or '\\' in name or ':' in name:
            raise ValueError(f'Unsafe absolute, drive, or backslash ZIP path: {name!r}')
        parts = [part for part in name.split('/') if part not in ('', '.')]
        if not parts or '..' in parts or len(parts) > 128 or len(name.encode('utf-8')) > 4096:
            raise ValueError(f'Unsafe or unsupported ZIP member path: {name!r}')
        key = unicodedata.normalize('NFC', '/'.join(parts)).casefold()
        if key in explicit:
            raise ValueError(f'duplicate normalized ZIP member: {name!r} and {explicit[key]!r}')
        is_directory = info.is_dir()
        mode = stat.S_IFMT(info.external_attr >> 16)
        if mode == stat.S_IFLNK:
            raise ValueError(f'ZIP symlink member rejected: {name!r}')
        if mode not in (0, stat.S_IFREG, stat.S_IFDIR):
            raise ValueError(f'Unsupported special ZIP member: {name!r}')
        if mode == stat.S_IFDIR and not is_directory or mode == stat.S_IFREG and is_directory:
            raise ValueError(f'Inconsistent ZIP member file/directory type: {name!r}')
        if info.flag_bits & (1 | 64):
            raise ValueError(f'Encrypted ZIP member rejected: {name!r}')
        if info.compress_type not in SUPPORTED_COMPRESSION:
            raise ValueError(f'Unsupported ZIP compression for {name!r}')
        ancestors = {'/'.join(key.split('/')[:i]) for i in range(1, len(parts))}
        if ancestors & files or (not is_directory and key in directories):
            raise ValueError(f'ZIP file/directory collision: {name!r}')
        explicit[key] = name
        directories.update(ancestors)
        if is_directory:
            directories.add(key)
            directory_count += 1
        else:
            files.add(key)
        size, packed = info.file_size, info.compress_size
        if size < 0 or packed < 0 or size > MAX_MEMBER_UNCOMPRESSED:
            raise ValueError(f'ZIP member declared size exceeds limit: {name!r}')
        ratio = size / packed if packed else (float('inf') if size else 0.0)
        if ratio > MAX_EXPANSION_RATIO:
            raise ValueError(f'ZIP member expansion ratio exceeds {MAX_EXPANSION_RATIO}: {name!r}')
        total += size
        compressed += packed
        maximum = max(maximum, size)
        max_ratio = max(max_ratio, ratio)
        if total > MAX_TOTAL_UNCOMPRESSED:
            raise ValueError(f'ZIP total declared uncompressed size exceeds {MAX_TOTAL_UNCOMPRESSED}')
    return {
        'member_count': len(members), 'file_count': len(members) - directory_count,
        'directory_count': directory_count, 'total_uncompressed_bytes': total,
        'total_compressed_bytes': compressed, 'max_member_uncompressed_bytes': maximum,
        'max_expansion_ratio': max_ratio,
        'limits': {'member_count': MAX_MEMBERS, 'total_uncompressed_bytes': MAX_TOTAL_UNCOMPRESSED,
                   'member_uncompressed_bytes': MAX_MEMBER_UNCOMPRESSED,
                   'expansion_ratio': MAX_EXPANSION_RATIO},
    }
