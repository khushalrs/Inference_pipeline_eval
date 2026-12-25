"""Save one runtime's detections, to compare or score later.

    clip  evenly spaced frames of the dashcam clip, for comparing runtimes with PyTorch
    tune  500 labelled COCO training images, for checking the engines

Usage:
    python3 scripts/save_detections.py --backend trt_int8 --dataset tune --data datasets \
        --models assets --output checks/tune_trt_int8.npz
"""

import argparse
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.backends import BACKENDS, create_backend, model_file
from src.detections import save
from src.frames import load_frames_file
from src.postprocessing import run_nms, scale_boxes
from src.preprocessing import letterbox, to_numpy_input
from src.results import read_json, sha256
from src.session import gpu_info, package_versions, require_t4

# The clip uses the speed test's box filter with a lower confidence, so near misses can be counted.
# COCO scoring uses the same settings as Ultralytics' own validation.
FILTERS = {
    'clip': {'conf_thres': 0.10, 'iou_thres': 0.45, 'max_det': 300},
    'tune': {'conf_thres': 0.001, 'iou_thres': 0.7, 'max_det': 300, 'multi_label': True, 'max_candidates': 30000},
}


def parse_args():
    p = argparse.ArgumentParser(description='Save detections')
    p.add_argument('--backend', required=True, choices=BACKENDS)
    p.add_argument('--dataset', required=True, choices=FILTERS)
    p.add_argument('--data', required=True, help='clip: the frames .npy file. tune: the datasets folder')
    p.add_argument('--models', required=True)
    p.add_argument('--output', required=True, help='The .npz file to write')
    p.add_argument('--limit', type=int, help='Use only this many images')
    p.add_argument('--rehearsal', action='store_true', help='Allow a machine without a T4')
    return p.parse_args()


def clip_images(path: str, limit: int):
    """Yield (frame number, padded image, padding, original shape), evenly spaced over the clip."""
    frames = load_frames_file(path)
    for index in np.linspace(0, len(frames) - 1, min(limit or len(frames), len(frames)), dtype=int):
        yield int(index), frames.images[index], frames.pad, frames.source_shape


def coco_images(folder: Path, labels: Path, limit: int):
    for item in read_json(labels)['images'][:limit]:
        image = cv2.imread(str(folder / item['file_name']))
        if image is None:
            raise FileNotFoundError(folder / item['file_name'])
        padded, _, pad = letterbox(image)
        yield item['id'], padded, pad, image.shape[:2]


def main():
    args = parse_args()
    require_t4(gpu_info(), args.rehearsal)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    backend = create_backend(args.backend, args.models, device, args.rehearsal)
    backend.load()
    if args.dataset == 'clip':
        source = clip_images(args.data, args.limit)
    else:
        source = coco_images(Path(args.data) / 'tuning', Path(args.data) / 'tuning.json', args.limit)

    images, boxes = [], []
    for image_id, padded, pad, shape in source:
        array = to_numpy_input(padded)
        backend.upload(array)
        found = run_nms(backend.run(), **FILTERS[args.dataset])[0]
        if len(found):
            found[:, :4] = scale_boxes(found[:, :4], shape, array.shape[-2:], pad)
        images.append(image_id)
        boxes.append(found.cpu().numpy())

    model = model_file(args.backend, args.models)
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    save(args.output, images, boxes, {
        'backend': args.backend, 'dataset': args.dataset, 'filter': FILTERS[args.dataset],
        'model_sha256': sha256(model) if os.path.exists(model) else None,
        'packages': package_versions(), 'rehearsal': args.rehearsal,
    })
    print(f'{args.backend}: {sum(map(len, boxes))} boxes on {len(images)} images -> {args.output}')


if __name__ == '__main__':
    main()
