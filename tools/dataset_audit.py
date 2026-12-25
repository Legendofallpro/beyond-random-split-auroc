#!/usr/bin/env python3
"""Non-destructive inventory of video/annotation datasets (directories or ZIP archives).

Never guesses the schema of annotations or loads image/video frames.
"""
import argparse
import csv
import hashlib
import io
import json
import shutil
import subprocess
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any
try:
    from .archive_safety import validate_archive
except ImportError:
    from archive_safety import validate_archive

VIDEO_EXTS = {'.mp4', '.avi', '.mov', '.mkv', '.webm'}
ANNOT_EXTS = {'.json', '.xml', '.txt'}


def inspect_annotation(raw: bytes, suffix: str) -> dict[str, Any]:
    if suffix != '.json':
        return {'annotation_kind': suffix.lstrip('.'), 'top_level_type': 'unparsed', 'top_level_keys': ''}
    try:
        obj = json.loads(raw)
    except (ValueError, UnicodeDecodeError):
        return {'annotation_kind': 'json', 'top_level_type': 'INVALID_JSON', 'top_level_keys': ''}
    keys = ','.join(sorted(str(k) for k in obj)[:60]) if isinstance(obj, dict) else ''
    return {'annotation_kind': 'json', 'top_level_type': type(obj).__name__, 'top_level_keys': keys}


def ffprobe_metadata(path: Path) -> dict[str, Any]:
    if shutil.which('ffprobe') is None:
        return {}
    cmd = ['ffprobe', '-v', 'error', '-select_streams', 'v:0', '-show_entries',
           'stream=width,height,nb_frames,avg_frame_rate,duration,pix_fmt', '-of', 'json', str(path)]
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=25, check=True)
        streams = json.loads(r.stdout).get('streams', [])
        return streams[0] if streams else {}
    except (ValueError, subprocess.SubprocessError, IndexError):
        return {}


def inventory_directory(base: Path) -> list[dict]:
    base = Path(base)
    root = base.resolve(strict=True)
    candidates = sorted(base.rglob('*'))
    # Validate all discovered links before any annotation read or ffprobe call,
    # including directory links that rglob does not descend into.
    for path in candidates:
        if path.is_symlink():
            try:
                resolved = path.resolve(strict=True)
            except (OSError, RuntimeError) as exc:
                raise ValueError(f'Unresolvable dataset symlink: {path}') from exc
            if not resolved.is_relative_to(root):
                raise ValueError(f'Dataset symlink points outside base: {path}')
    files = [x for x in candidates if x.is_file()]
    ann_by_parent = defaultdict(list)
    for path in files:
        if path.suffix.lower() in ANNOT_EXTS:
            ann_by_parent[path.parent].append(path)
    out = []
    for video in files:
        if video.suffix.lower() not in VIDEO_EXTS:
            continue
        annotations = sorted(ann_by_parent.get(video.parent, []))
        entry = {'video': str(video.relative_to(base)), 'bytes': video.stat().st_size,
                 'scenario': str(video.parent.relative_to(base)),
                 'annotations': '|'.join(str(a.relative_to(base)) for a in annotations),
                 'annotations_found': len(annotations), 'source': 'directory'}
        entry.update({f'video_{k}': v for k,v in ffprobe_metadata(video).items()})
        if annotations:
            try:
                entry.update(inspect_annotation(annotations[0].read_bytes(), annotations[0].suffix.lower()))
            except OSError:
                entry['top_level_type'] = 'READ_ERROR'
        out.append(entry)
    return out


def inventory_zip(path: Path) -> tuple[list[dict], bool]:
    out = []
    with zipfile.ZipFile(path) as z:
        validate_archive(z)
        names = [n for n in z.namelist() if not n.endswith('/')]
        ann_by_parent = defaultdict(list)
        for name in names:
            if Path(name).suffix.lower() in ANNOT_EXTS:
                ann_by_parent[str(Path(name).parent)].append(name)
        for video in sorted(n for n in names if Path(n).suffix.lower() in VIDEO_EXTS):
            anns = sorted(ann_by_parent.get(str(Path(video).parent), []))
            entry = {'video': video, 'bytes': z.getinfo(video).file_size,
                     'scenario': str(Path(video).parent), 'annotations': '|'.join(anns),
                     'annotations_found': len(anns), 'source': 'zip'}
            if anns:
                try:
                    a = anns[0]
                    if z.getinfo(a).file_size > 30_000_000:
                        entry['top_level_type'] = 'SKIPPED_LARGE_ANNOTATION'
                    else:
                        entry.update(inspect_annotation(z.read(a), Path(a).suffix.lower()))
                except Exception as exc:
                    entry['top_level_type'] = 'READ_ERROR_' + type(exc).__name__
            out.append(entry)
        corruption = z.testzip() is not None  # CRC validation; can be slow on large files
    return out, corruption


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('input', type=Path, help='Dataset folder or .zip')
    p.add_argument('--out', type=Path, required=True, help='Audit output folder')
    args = p.parse_args()
    if not args.input.exists():
        p.error(f'Input does not exist: {args.input}')
    args.out.mkdir(parents=True, exist_ok=True)
    if args.input.is_dir():
        rows = inventory_directory(args.input)
        corrupt = False
    elif args.input.suffix.lower() == '.zip':
        rows, corrupt = inventory_zip(args.input)
    else:
        p.error('Input must be a directory or .zip')
    if not rows:
        print('WARNING: No video files found. Inspect dataset structure manually.')
    columns = sorted(set().union(*(x.keys() for x in rows))) if rows else ['video','annotations']
    with (args.out/'video_inventory.csv').open('w', newline='', encoding='utf-8') as f:
        w=csv.DictWriter(f, fieldnames=columns)
        w.writeheader(); w.writerows(rows)
    summary = {'input': str(args.input.resolve()), 'video_count':len(rows),
               'videos_with_annotation_neighbors':sum(bool(x['annotations_found']) for x in rows),
               'annotation_schema_counts': dict(Counter(x.get('top_level_type','not_found') for x in rows)),
               'archive_crc_error':corrupt, 'notes': [
                   'This inventory does not validate bounding boxes or label semantics.',
                   'Frame-level independence, subjects, scenes and session grouping are UNKNOWN until metadata is inspected.',
                   'For ZIP files, ffprobe is not run on videos without extraction.' ]}
    (args.out/'audit_summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(json.dumps(summary, indent=2))

if __name__=='__main__':
    main()
