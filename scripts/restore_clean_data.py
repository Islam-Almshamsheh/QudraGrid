"""Restore the original clean Phase 1 CSV losslessly from the GitHub-safe gzip copy.

Usage:
    python scripts/restore_clean_data.py
    python scripts/restore_clean_data.py --verify-only
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / 'source_data/phase1/clean_dataset_manifest.json'


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verify-only', action='store_true', help='verify the lossless archive without writing the CSV')
    args = parser.parse_args()
    info = json.loads(MANIFEST.read_text(encoding='utf-8'))
    archive = ROOT / info['compressed_relpath']
    target = ROOT / info['original_relpath']
    expected = info['original_sha256']
    if not archive.is_file():
        raise SystemExit(f'Missing archive: {archive}')
    if target.exists():
        if sha256(target) != expected:
            raise SystemExit('Existing CSV has different content. Refusing to overwrite.')
        print('Original CSV already exists, checksum OK:', target)
        return
    digest = hashlib.sha256()
    target.parent.mkdir(parents=True, exist_ok=True)
    temp = target.with_suffix(target.suffix + '.partial')
    try:
        with gzip.open(archive, 'rb') as fin:
            if args.verify_only:
                byte_count = 0
                for chunk in iter(lambda: fin.read(1024 * 1024), b''):
                    digest.update(chunk)
                    byte_count += len(chunk)
            else:
                with temp.open('wb') as fout:
                    byte_count = 0
                    for chunk in iter(lambda: fin.read(1024 * 1024), b''):
                        digest.update(chunk)
                        fout.write(chunk)
                        byte_count += len(chunk)
        if digest.hexdigest() != expected or byte_count != info['uncompressed_size_bytes']:
            raise SystemExit('CSV checksum or length mismatch. No restored file was installed.')
        if not args.verify_only:
            temp.replace(target)
        print('PASS original dataset integrity', byte_count, 'bytes', digest.hexdigest())
        if not args.verify_only:
            print('Restored:', target)
    finally:
        temp.unlink(missing_ok=True)


if __name__ == '__main__':
    main()
