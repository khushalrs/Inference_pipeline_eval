"""Score saved detections against COCO labels.

Usage:
    python3 scripts/score_accuracy.py --detections checks/tune_trt_int8.npz \
        --labels datasets/tuning.json --output checks/map_trt_int8.json
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.coco_eval import score
from src.detections import load
from src.results import write_json


def parse_args():
    p = argparse.ArgumentParser(description='Score detections with COCO mAP')
    p.add_argument('--detections', required=True)
    p.add_argument('--labels', required=True)
    p.add_argument('--output', required=True)
    return p.parse_args()


def main():
    args = parse_args()
    detections, details = load(args.detections)
    result = score(args.labels, detections)
    write_json(args.output, {key: details[key] for key in ('backend', 'dataset', 'filter', 'model_sha256')} | result)
    print(f'{details["backend"]}: mAP 50-95 {result["map"]:.2f}, mAP 50 {result["map50"]:.2f} on {len(detections)} images')


if __name__ == '__main__':
    main()
