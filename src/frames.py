"""Decode the clip once and reuse the same 640x640 frames in every run."""

import os
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from src.preprocessing import letterbox
from src.results import read_json, sha256, write_json


@dataclass
class Frames:
    images: np.ndarray    # (count, height, width, 3), BGR, 8-bit
    pad: tuple            # (left, top) padding added by letterbox
    source_shape: tuple   # (height, width) of the video
    fps: float
    checksum: str

    def __len__(self):
        return len(self.images)


def _details_path(path) -> Path:
    return Path(path).with_suffix('.json')


def save_frames(video: str, output: str, size: int = 640, limit: int = None) -> dict:
    """Write every frame, resized and padded, to one .npy file with a .json file of details."""
    capture = cv2.VideoCapture(video)
    if not capture.isOpened():
        raise FileNotFoundError(f'Cannot open video: {video}')
    expected = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    count = min(expected, limit or expected)
    source_shape = (int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)), int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)))
    fps = capture.get(cv2.CAP_PROP_FPS)

    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    partial = output.with_name(output.name + '.partial')
    images = np.lib.format.open_memmap(partial, 'w+', np.uint8, (count, size, size, 3))
    done, pad = 0, (0, 0)
    while done < count:
        ok, frame = capture.read()
        if not ok:
            break
        images[done], _, pad = letterbox(frame, (size, size))
        done += 1
        if done % 250 == 0:
            print(f'  {done}/{count} frames', flush=True)
    complete = done == count and (limit is not None or not capture.read()[0])
    capture.release()
    images.flush()
    del images
    if not complete:
        partial.unlink()
        raise RuntimeError(f'{video} says it has {expected} frames, but {done} were read. The file may be damaged.')
    os.replace(partial, output)

    details = {
        'count': count, 'size': size, 'pad': list(pad), 'source_shape': list(source_shape),
        'fps': fps, 'sha256': sha256(output),
    }
    write_json(_details_path(output), details)
    return details


def frames_are_valid(path) -> bool:
    details = _details_path(path)
    return Path(path).exists() and details.exists() and sha256(path) == read_json(details)['sha256']


def load_frames_file(path, limit: int = None) -> Frames:
    """Read the frames fully into memory, so the disk plays no part in the timing."""
    details = read_json(_details_path(path))
    images = np.load(path, mmap_mode='r') if limit else np.load(path)
    if limit:
        images = np.array(images[:limit])
    return Frames(images, tuple(details['pad']), tuple(details['source_shape']), details['fps'], details['sha256'])
