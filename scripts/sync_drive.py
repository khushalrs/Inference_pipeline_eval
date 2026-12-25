"""Copy the prepared files to Drive, or back to a new machine, and check every file.

Usage:
    python3 scripts/sync_drive.py --save    --local /content/bench/assets --drive /content/drive/MyDrive/dashcam-bench/assets
    python3 scripts/sync_drive.py --restore --local /content/bench/assets --drive /content/drive/MyDrive/dashcam-bench/assets
"""

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.results import copy_file, read_json, sha256, write_json

MANIFEST = 'checksums.json'


def parse_args():
    p = argparse.ArgumentParser(description='Copy prepared files to or from Drive')
    direction = p.add_mutually_exclusive_group(required=True)
    direction.add_argument('--save', action='store_true')
    direction.add_argument('--restore', action='store_true')
    p.add_argument('--local', required=True)
    p.add_argument('--drive', required=True)
    return p.parse_args()


def load_manifest(drive: Path) -> dict:
    path = drive / MANIFEST
    return read_json(path) if path.exists() else {}


def save(local: Path, drive: Path) -> None:
    manifest = load_manifest(drive)
    for file in sorted(local.iterdir()):
        if not file.is_file() or file.name.endswith('.partial') or file.name == MANIFEST:
            continue
        checksum, copy = sha256(file), drive / file.name
        if manifest.get(file.name) == checksum and copy.exists() and copy.stat().st_size == file.stat().st_size:
            continue
        print(f'  saving {file.name} ({file.stat().st_size / 1e6:.1f} MB)', flush=True)
        copy_file(file, copy)
        manifest[file.name] = checksum
        write_json(drive / MANIFEST, manifest)  # after each file, so an interruption loses little
    print(f'{len(manifest)} files are saved in {drive}')


def restore(local: Path, drive: Path) -> None:
    manifest = load_manifest(drive)
    for name, checksum in manifest.items():
        target = local / name
        if target.exists() and sha256(target) == checksum:
            continue
        print(f'  restoring {name}', flush=True)
        copy_file(drive / name, target)
        if sha256(target) != checksum:
            target.unlink()
            sys.exit(f'{name} on Drive does not match its checksum. Delete it there and repeat part 1.')
    print(f'{len(manifest)} files are ready in {local}' if manifest else 'Nothing is saved on Drive yet.')


def main():
    args = parse_args()
    local, drive = Path(args.local), Path(args.drive)
    local.mkdir(parents=True, exist_ok=True)
    drive.mkdir(parents=True, exist_ok=True)
    save(local, drive) if args.save else restore(local, drive)


if __name__ == '__main__':
    main()
