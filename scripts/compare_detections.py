"""Report how well one runtime's detections agree with another's.

Usage:
    python3 scripts/compare_detections.py --reference checks/clip_pytorch.npz \
        --candidate checks/clip_trt_fp32.npz --output checks/match_trt_fp32.json
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.detections import load
from src.matching import compare
from src.results import write_json


def parse_args():
    p = argparse.ArgumentParser(description='Compare detections')
    p.add_argument('--reference', required=True)
    p.add_argument('--candidate', required=True)
    p.add_argument('--output', required=True)
    return p.parse_args()


def main():
    args = parse_args()
    reference, reference_details = load(args.reference)
    candidate, details = load(args.candidate)
    if list(reference) != list(candidate):
        sys.exit('The two files cover different images.')
    result = compare(list(reference.values()), list(candidate.values()))
    write_json(args.output, {
        'reference': reference_details['backend'], 'candidate': details['backend'],
        'model_sha256': details['model_sha256'], **result,
    })
    share = f'{result["found_share"]:.2%}' if result['reference_boxes'] else 'no boxes to compare'
    print(f'{details["backend"]} finds {share} of {reference_details["backend"]} detections; '
          f'{result["missed"]} missed ({result["missed_but_just_below_threshold"]} just under the threshold), '
          f'{result["extra"]} extra')


if __name__ == '__main__':
    main()
