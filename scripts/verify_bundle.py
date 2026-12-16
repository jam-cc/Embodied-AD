#!/usr/bin/env python3
"""Verify each packaged file, including model/backbone bytes, without CUDA."""
import argparse
import hashlib
from pathlib import Path


def digest(path):
    value = hashlib.sha256()
    with path.open('rb') as stream:
        for data in iter(lambda: stream.read(4*1024*1024), b''):
            value.update(data)
    return value.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1])
    ap.add_argument('--categories', nargs='+', choices=('bag0', 'bottle3', 'bowl5'),
                    help='Verify shared files and the chosen category archives')
    args = ap.parse_args()
    root = args.root.resolve()
    checked = 0
    for line in (root/'SHA256SUMS').read_text().splitlines():
        expected, relative = line.split('  ', 1)
        parts = Path(relative).parts
        if args.categories and len(parts) >= 3 and parts[0] == 'models':
            if parts[1] not in args.categories:
                continue
        path = (root/relative).resolve()
        if not path.is_relative_to(root) or digest(path) != expected:
            raise SystemExit(f'Checksum failed: {relative}')
        checked += 1
    print(f'OK: {checked} files match SHA-256')


if __name__ == '__main__':
    main()
