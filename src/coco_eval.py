"""Score detections with the official COCO code."""

import contextlib
import io

import numpy as np

# YOLO numbers its 80 classes 0-79. COCO's own numbers go up to 90 and leave gaps.
COCO_IDS = tuple(i for i in range(1, 91) if i not in (12, 26, 29, 30, 45, 66, 68, 69, 71, 83))


def to_coco_results(detections: dict) -> list:
    """Convert {image id: rows of x1, y1, x2, y2, confidence, class} to the COCO result format."""
    return [
        {
            'image_id': int(image), 'category_id': COCO_IDS[int(row[5])], 'score': float(row[4]),
            'bbox': [float(row[0]), float(row[1]), float(row[2] - row[0]), float(row[3] - row[1])],
        }
        for image, rows in detections.items() for row in rows
    ]


def score(labels_path: str, detections: dict) -> dict:
    """Return mAP in points (0-100) over the images in `detections`."""
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    results = to_coco_results(detections)
    if not results:
        return {'map': 0.0, 'map50': 0.0, 'map_small': 0.0, 'map_medium': 0.0, 'map_large': 0.0, 'per_class': {}}
    with contextlib.redirect_stdout(io.StringIO()):
        labels = COCO(labels_path)
        evaluation = COCOeval(labels, labels.loadRes(results), 'bbox')
        evaluation.params.imgIds = sorted(int(image) for image in detections)
        evaluation.evaluate()
        evaluation.accumulate()
        evaluation.summarize()
    # precision: overlap thresholds x recall steps x classes x object sizes x detection limits
    precision = evaluation.eval['precision'][:, :, :, 0, -1]
    per_class = {}
    for index, category in enumerate(evaluation.params.catIds):
        values = precision[:, :, index]
        values = values[values > -1]
        if values.size:
            per_class[labels.cats[category]['name']] = round(float(np.mean(values)) * 100, 2)
    names = {'map': 0, 'map50': 1, 'map_small': 3, 'map_medium': 4, 'map_large': 5}
    scores = {name: round(float(evaluation.stats[index]) * 100, 3) for name, index in names.items()}
    return {'images': len(detections), **scores, 'per_class': per_class}
