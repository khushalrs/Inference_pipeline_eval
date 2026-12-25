"""Store detections compactly: all boxes in one array, plus the image each one belongs to."""

import json

import numpy as np


def save(path, images: list, boxes: list, details: dict) -> None:
    """`boxes[i]` holds rows of x1, y1, x2, y2, confidence, class for `images[i]`."""
    np.savez_compressed(
        path, images=np.array(images, dtype=np.int64), counts=np.array([len(b) for b in boxes], dtype=np.int64),
        boxes=np.concatenate([np.asarray(b, dtype=np.float32).reshape(-1, 6) for b in boxes]),
        details=json.dumps(details),
    )


def load(path) -> tuple:
    """Return ({image: boxes}, details)."""
    with np.load(path) as data:
        parts = np.split(data['boxes'], np.cumsum(data['counts'])[:-1])
        return dict(zip(data['images'].tolist(), parts)), json.loads(str(data['details']))
