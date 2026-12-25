"""Download COCO training images for INT8 calibration and for checking the engines.

The two sets never overlap, and neither is used for the final accuracy score. The same seed
always picks the same images.

Usage:
    python3 scripts/get_datasets.py --output datasets --selection assets/coco_selection.json
"""

import argparse
import json
import os
import random
import shutil
import sys
import time
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.results import read_json, write_json

ANNOTATIONS = 'http://images.cocodataset.org/annotations/annotations_trainval2017.zip'
IMAGES = 'http://images.cocodataset.org/train2017/{}'


def parse_args():
    p = argparse.ArgumentParser(description='Download COCO training images')
    p.add_argument('--output', required=True, help='Folder for the images')
    p.add_argument('--selection', required=True, help='JSON file that records the chosen images and their labels')
    p.add_argument('--calibration', type=int, default=200, help='Images for INT8 calibration')
    p.add_argument('--tuning', type=int, default=500, help='Images for checking the engines')
    p.add_argument('--seed', type=int, default=2026)
    return p.parse_args()


def download(url: str, target: Path, attempts: int = 4) -> None:
    if target.exists():
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + '.partial')
    for attempt in range(1, attempts + 1):
        try:
            with urllib.request.urlopen(url, timeout=60) as source, open(partial, 'wb') as f:
                shutil.copyfileobj(source, f, 1 << 20)
                size = source.headers.get('Content-Length')
            if size and partial.stat().st_size != int(size):
                raise OSError(f'{url} was cut short')
            os.replace(partial, target)
            return
        except OSError:
            if attempt == attempts:
                raise
            time.sleep(2 ** attempt)


def select(args, folder: Path) -> dict:
    """Pick the images and keep only their labels, so the large label file is needed once."""
    archive = folder / 'annotations_trainval2017.zip'
    print('Downloading the COCO labels (253 MB) ...')
    download(ANNOTATIONS, archive)
    with zipfile.ZipFile(archive) as z:
        labels = json.loads(z.read('annotations/instances_train2017.json'))
    images = sorted(labels['images'], key=lambda image: image['id'])
    chosen = random.Random(args.seed).sample(images, args.calibration + args.tuning)
    tuning = chosen[args.calibration:]
    ids = {image['id'] for image in tuning}
    archive.unlink()
    return {
        'seed': args.seed,
        'calibration': sorted(image['file_name'] for image in chosen[:args.calibration]),
        'tuning': {
            'images': [{key: image[key] for key in ('id', 'file_name', 'width', 'height')} for image in tuning],
            'annotations': [
                {key: item[key] for key in ('id', 'image_id', 'category_id', 'bbox', 'area', 'iscrowd')}
                for item in labels['annotations'] if item['image_id'] in ids
            ],
            'categories': labels['categories'],
        },
    }


def main():
    args = parse_args()
    folder = Path(args.output)
    if not os.path.exists(args.selection):
        write_json(args.selection, select(args, folder))
    selection = read_json(args.selection)
    found = (selection['seed'], len(selection['calibration']), len(selection['tuning']['images']))
    if found != (args.seed, args.calibration, args.tuning):
        sys.exit(f'{args.selection} was made with other settings. Delete it to choose again.')

    names = {
        'calibration': selection['calibration'],
        'tuning': [image['file_name'] for image in selection['tuning']['images']],
    }
    for name, files in names.items():
        with ThreadPoolExecutor(8) as pool:
            list(pool.map(lambda file: download(IMAGES.format(file), folder / name / file), files))
        print(f'{len(files)} {name} images are in {folder / name}')
    write_json(folder / 'tuning.json', selection['tuning'])


if __name__ == '__main__':
    main()
